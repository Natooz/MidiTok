//! Private C ABI for the optional Hugging Face model. Each base ID maps to one Unicode scalar.
use ahash::AHashMap;
use compact_str::CompactString;
use serde_json::{json, Value};
use std::ffi::{c_char, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use tk_train::{BpeTrainer, UnigramTrainer};
use tokenizers::{models::unigram::Unigram, vocab::AddedToken, EncodeOptions, Tokenizer};

fn symbol(id: u32) -> Result<char, String> {
    char::from_u32(id.checked_add(33).ok_or("ID overflow")?)
        .ok_or_else(|| "Base ID outside the model alphabet".into())
}

#[derive(serde::Deserialize)]
struct Options {
    max_input_chars_per_word: usize,
    unk_token: u32,
    min_frequency: u64,
    limit_alphabet: usize,
    max_token_length: usize,
    continuing_subword_prefix: String,
    end_of_word_suffix: String,
    shrinking_factor: f64,
    n_sub_iterations: u32,
    max_piece_length: usize,
}

type Counts = AHashMap<CompactString, u64>;

/// Allocate an empty training word counter for the C++ caller.
#[no_mangle]
pub extern "C" fn mt_counts_new() -> *mut Counts {
    Box::into_raw(Box::new(Counts::default()))
}

/// # Safety
/// Pass a live counter from mt_counts_new exactly once.
#[no_mangle]
pub unsafe extern "C" fn mt_counts_free(counts: *mut Counts) {
    drop(Box::from_raw(counts));
}

/// Count one segmented sequence. Both the input and the map belong to the caller.
///
/// # Safety
/// The caller lends exclusive access to counts and a readable slice of len IDs.
#[no_mangle]
pub unsafe extern "C" fn mt_counts_add(
    counts: *mut Counts,
    ids: *const u32,
    len: usize,
    special: u32,
) -> *mut c_char {
    boundary(|| {
        // Special symbols (including MMM track markers) are isolated at inference.
        for word in std::slice::from_raw_parts(ids, len).split(|&id| id == u32::MAX || id < special)
        {
            if !word.is_empty() {
                let key = word
                    .iter()
                    .copied()
                    .map(symbol)
                    .collect::<Result<CompactString, _>>()?;
                *(*counts).entry(key).or_default() += 1;
            }
        }
        Ok(())
    })
}

/// Describe an isolated MIDI symbol in Hugging Face's added vocabulary.
fn added_token(id: usize, content: &str, special: bool) -> Value {
    json!({
        "id": id, "content": content, "special": special, "normalized": !special,
        "single_word": false, "lstrip": false, "rstrip": false, "control": false,
    })
}

/// Train from the accumulated frequencies and return the spec for the immutable 1.x engine.
fn train(
    name: &str,
    size: usize,
    base: u32,
    special: u32,
    opts: &Options,
    counts: Counts,
) -> tokenizers::Result<Value> {
    if counts.is_empty() {
        return Err("No training tokens".into());
    }
    let alphabet = (special..base)
        .map(symbol)
        .collect::<Result<std::collections::HashSet<_>, _>>()?;
    let reserved = (0..special)
        .map(|id| Ok(AddedToken::from(symbol(id)?.to_string(), true)))
        .collect::<Result<Vec<_>, String>>()?;
    let added = reserved
        .iter()
        .enumerate()
        .map(|(id, token)| added_token(id, &token.content, true))
        .collect::<Vec<_>>();
    let model = if name == "Unigram" {
        let trainer = UnigramTrainer::builder()
            .vocab_size(size.try_into()?)
            .show_progress(false)
            .initial_alphabet(alphabet.into_iter().collect())
            .special_tokens(reserved)
            .max_piece_length(opts.max_piece_length)
            .n_sub_iterations(opts.n_sub_iterations)
            .shrinking_factor(opts.shrinking_factor)
            .unk_token(if opts.unk_token == u32::MAX {
                None
            } else {
                Some(symbol(opts.unk_token)?.to_string())
            })
            .build()?;
        let sentences = counts
            .into_iter()
            .map(|(word, count)| Ok((word.to_string(), u32::try_from(count)?)))
            .collect::<tokenizers::Result<Vec<_>>>()?;
        let mut model = Unigram::default();
        trainer.do_train(sentences, &mut model)?;
        json!({
            "type": name, "vocab": model.vocab(), "unk_id": model.unk_id(),
            "byte_fallback": false,
        })
    } else {
        // HF's WordPiece trainer also trains BPE and transfers its vocabulary.
        let mut builder = BpeTrainer::builder()
            .vocab_size(size)
            // HF applies the length cap only after its first pair merge.
            .min_frequency(if opts.max_token_length == 1 {
                u64::MAX
            } else {
                opts.min_frequency
            })
            .show_progress(false)
            .initial_alphabet(alphabet)
            .special_tokens(reserved)
            .limit_alphabet(opts.limit_alphabet)
            .max_token_length(Some(opts.max_token_length));
        if name == "WordPiece" || !opts.continuing_subword_prefix.is_empty() {
            builder = builder.continuing_subword_prefix(opts.continuing_subword_prefix.clone());
        }
        if !opts.end_of_word_suffix.is_empty() {
            builder = builder.end_of_word_suffix(opts.end_of_word_suffix.clone());
        }
        let (vocab, merges, _) = builder.build().do_train(&counts)?;
        if name == "WordPiece" {
            json!({
                "type": name, "vocab": vocab, "unk_token": symbol(opts.unk_token)?,
                "max_input_chars_per_word": opts.max_input_chars_per_word,
                "continuing_subword_prefix": opts.continuing_subword_prefix,
                "end_of_word_suffix": opts.end_of_word_suffix,
            })
        } else {
            json!({
                "type": name, "vocab": vocab, "merges": merges, "byte_level": false,
                "continuing_subword_prefix": opts.continuing_subword_prefix,
                "end_of_word_suffix": opts.end_of_word_suffix,
            })
        }
    };
    Ok(json!({"version": "2.0", "model": model, "added_tokens": added}))
}

// Never unwind past the C ABI. A null result denotes success.
fn boundary(f: impl FnOnce() -> tokenizers::Result<()>) -> *mut c_char {
    let message = match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => return std::ptr::null_mut(),
        Ok(Err(err)) => err.to_string(),
        Err(_) => "Tokenizer engine panic".to_owned(),
    };
    CString::new(message.replace('\0', " ")).unwrap().into_raw()
}

/// A WordPiece model only stores the continuation prefix. Keep its trainer suffix
/// with the serialized model and apply it to each word at inference.
pub struct Engine {
    tokenizer: Tokenizer,
    special: u32,
    prefix: String,
    suffix: String,
    wordpiece_limit: Option<usize>,
}

/// Strip model decorations before mapping learned pieces back to MIDI symbols.
fn undecorate<'a>(piece: &'a str, prefix: &str, suffix: &str) -> &'a str {
    if piece.chars().nth(1).is_none() {
        return piece;
    }
    let body = piece.strip_prefix(prefix).unwrap_or(piece);
    body.strip_suffix(suffix).unwrap_or(body)
}

/// Train from word counts or load a serialized tokenizer. The caller owns both outputs.
///
/// # Safety
/// Strings must be NUL-terminated. Outputs must be writable and distinct.
/// For training, counts must be a live, exclusively borrowed counter.
#[no_mangle]
pub unsafe extern "C" fn mt_model_open(
    name: *const c_char,
    size: usize,
    base: u32,
    special: u32,
    options: *const c_char,
    counts: *mut Counts,
    model: *mut *mut Engine,
    state: *mut *mut c_char,
) -> *mut c_char {
    boundary(|| {
        let text = CStr::from_ptr(name).to_str()?;
        let mut saved = if size == 0 {
            let mut data: Value = serde_json::from_str(text)?;
            // Upgrade the embedded Hugging Face 1.0 spec in existing MidiTok 4 files.
            tokenizers::canonicalize_value(&mut data)?;
            data
        } else {
            let opts: Options = serde_json::from_slice(CStr::from_ptr(options).to_bytes())?;
            train(
                text,
                size,
                base,
                special,
                &opts,
                std::mem::take(&mut *counts),
            )?
        };
        let prefix = saved["model"]["continuing_subword_prefix"]
            .as_str()
            .unwrap_or("")
            .to_string();
        let suffix = saved["model"]["end_of_word_suffix"]
            .as_str()
            .unwrap_or("")
            .to_string();
        // Only the runtime WordPiece engine counts the suffix toward the input limit.
        let wordpiece_limit = if saved["model"]["type"] == "WordPiece" {
            let limit = saved["model"]["max_input_chars_per_word"]
                .as_u64()
                .ok_or("Missing WordPiece input limit")? as usize;
            saved["model"]["max_input_chars_per_word"] =
                limit.saturating_add(suffix.chars().count()).into();
            Some(limit)
        } else {
            None
        };
        let mut tokenizer = tokenizers::from_json(&saved.to_string())?;
        // A limited alphabet or a later vocabulary extension can leave singletons
        // outside the trained model. Recompile only if the added vocabulary changes.
        let mut next = tokenizer.get_vocab_size(true);
        for id in 0..base {
            let piece = symbol(id)?.to_string();
            if tokenizer.token_to_id(&piece).is_none() {
                saved["added_tokens"]
                    .as_array_mut()
                    .ok_or("Missing added tokens")?
                    .push(added_token(next, &piece, false));
                next += 1;
            }
        }
        if next != tokenizer.get_vocab_size(true) {
            tokenizer = tokenizers::from_json(&saved.to_string())?;
        }
        if let Some(limit) = wordpiece_limit {
            saved["model"]["max_input_chars_per_word"] = limit.into();
        }
        let mut expansions = Vec::new();
        for id in 0..tokenizer.get_vocab_size(true) {
            let piece = tokenizer
                .id_to_token(id as u32)
                .ok_or("Invalid learned ID")?;
            let row = undecorate(&piece, &prefix, &suffix)
                .chars()
                .map(|ch| {
                    (ch as u32)
                        .checked_sub(33)
                        .filter(|&v| v < base)
                        .ok_or("Invalid model alphabet")
                })
                .collect::<Result<Vec<_>, _>>()?;
            if row.is_empty() {
                return Err("Affix conflicts with the MIDI alphabet".into());
            }
            expansions.push((piece, row));
        }
        let data = serde_json::to_string(&(saved.to_string(), expansions))?;
        *state = CString::new(data)?.into_raw();
        *model = Box::into_raw(Box::new(Engine {
            tokenizer,
            special,
            prefix,
            suffix,
            wordpiece_limit,
        }));
        Ok(())
    })
}

/// Output capacity equals input length because each input symbol is one base ID.
///
/// # Safety
/// The engine and input must stay live. The caller provides disjoint buffers
/// for len input IDs, len output IDs and the output length.
#[no_mangle]
pub unsafe extern "C" fn mt_model_encode(
    model: *const Engine,
    ids: *const u32,
    len: usize,
    out: *mut u32,
    written: *mut usize,
) -> *mut c_char {
    boundary(|| {
        let engine = &*model;
        let mut count = 0;
        let mut text = String::new();
        let mut decoded = String::new();
        let mut encoded = Vec::new();
        let options = EncodeOptions::no_specials();
        let mut input = std::slice::from_raw_parts(ids, len);
        while let Some(&first) = input.first() {
            if first == u32::MAX || first < engine.special {
                if first != u32::MAX {
                    *out.add(count) = first;
                    count += 1;
                }
                input = &input[1..];
                continue;
            }
            let n = input
                .iter()
                .position(|&id| id == u32::MAX || id < engine.special)
                .unwrap_or(input.len());
            let (word, rest) = input.split_at(n);
            input = rest;
            // Reuse the buffers across bars or beats in the same stream.
            text.clear();
            for &id in word {
                text.push(symbol(id)?);
            }
            let word_bytes = text.len();
            if engine.wordpiece_limit.is_some() {
                text.push_str(&engine.suffix);
            }
            encoded.clear();
            engine
                .tokenizer
                .encode_into(&text, &options, &mut encoded)?;
            // Decorated BPE can drop previously unseen positional variants.
            // Fall back to the base symbols instead of silently dropping notes.
            if engine.wordpiece_limit.is_none_or(|limit| n <= limit)
                && (!engine.prefix.is_empty() || !engine.suffix.is_empty())
            {
                decoded.clear();
                for token in &encoded {
                    let piece = engine
                        .tokenizer
                        .id_to_token(token.id())
                        .ok_or("Invalid learned ID")?;
                    decoded.push_str(undecorate(&piece, &engine.prefix, &engine.suffix));
                }
                if decoded != text[..word_bytes] {
                    encoded.clear();
                    for &id in word {
                        let singleton = engine
                            .tokenizer
                            .token_to_id(&symbol(id)?.to_string())
                            .ok_or("Missing base symbol")?;
                        encoded.push(singleton.into());
                    }
                }
            }
            if encoded.len() > n {
                return Err("Unexpected learned sequence length".into());
            }
            for token in &encoded {
                *out.add(count) = token.id();
                count += 1;
            }
        }
        *written = count;
        Ok(())
    })
}
/// # Safety
/// Pass a live engine returned by mt_model_open exactly once.
#[no_mangle]
pub unsafe extern "C" fn mt_model_free(model: *mut Engine) {
    drop(Box::from_raw(model));
}
/// # Safety
/// Pass a non-null state or error string allocated by this bridge exactly once.
#[no_mangle]
pub unsafe extern "C" fn mt_string_free(text: *mut c_char) {
    drop(CString::from_raw(text));
}
