//! Private C ABI for the optional Hugging Face model. Each base ID maps to one Unicode scalar.
use std::ffi::{c_char, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use tokenizers::{
    models::{
        bpe::{BpeTrainer, BPE},
        unigram::{Unigram, UnigramTrainer},
        wordpiece::{WordPiece, WordPieceTrainer},
        TrainerWrapper,
    },
    Tokenizer,
};

fn symbol(id: u32) -> Result<char, String> {
    char::from_u32(id.checked_add(33).ok_or("ID overflow")?)
        .ok_or_else(|| "Base ID outside the model alphabet".into())
}

fn words(ids: &[u32], skip_specials: u32) -> Result<Vec<String>, String> {
    ids.split(|&v| v == u32::MAX || v < skip_specials)
        .filter(|word| !word.is_empty())
        .map(|word| word.iter().copied().map(symbol).collect())
        .collect()
}

fn train(
    name: &str,
    size: usize,
    base: u32,
    special: u32,
    limit: usize,
    unknown: u32,
    min_frequency: u64,
    ids: &[u32],
) -> tokenizers::Result<Tokenizer> {
    let alphabet = (special..base)
        .map(symbol)
        .collect::<Result<std::collections::HashSet<_>, _>>()?;
    let reserved = (0..special)
        .map(|id| Ok(tokenizers::AddedToken::from(symbol(id)?.to_string(), true)))
        .collect::<Result<Vec<_>, String>>()?;
    let (mut tokenizer, mut trainer): (Tokenizer, TrainerWrapper) = match name {
        "BPE" => (
            Tokenizer::new(BPE::default()),
            BpeTrainer::builder()
                .vocab_size(size)
                .min_frequency(min_frequency)
                .show_progress(false)
                .initial_alphabet(alphabet)
                .special_tokens(reserved)
                .build()
                .into(),
        ),
        "WordPiece" => (
            Tokenizer::new(
                WordPiece::builder()
                    .continuing_subword_prefix(String::new())
                    .max_input_chars_per_word(limit)
                    .unk_token(symbol(unknown)?.to_string())
                    .build()?,
            ),
            WordPieceTrainer::builder()
                .vocab_size(size)
                .min_frequency(min_frequency)
                .show_progress(false)
                .initial_alphabet(alphabet)
                .special_tokens(reserved)
                .continuing_subword_prefix(String::new())
                .build()
                .into(),
        ),
        "Unigram" => (
            Tokenizer::new(Unigram::default()),
            UnigramTrainer::builder()
                .vocab_size(size.try_into()?)
                .show_progress(false)
                .initial_alphabet(alphabet.into_iter().collect())
                .special_tokens(reserved)
                .build()?
                .into(),
        ),
        _ => return Err("Expected BPE, WordPiece or Unigram".into()),
    };
    // At inference the engine isolates reserved symbols such as MMM track markers.
    // Learning them again as ordinary pieces also duplicates Unigram vocabulary IDs.
    let samples = words(ids, special)?;
    if samples.is_empty() {
        return Err("No training tokens".into());
    }
    tokenizer.train(&mut trainer, samples.into_iter())?;
    Ok(tokenizer)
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

/// Train from segmented IDs or load a serialized tokenizer. The caller owns both outputs.
#[no_mangle]
pub unsafe extern "C" fn mt_model_open(
    name: *const c_char,
    size: usize,
    base: u32,
    special: u32,
    limit: usize,
    unknown: u32,
    min_frequency: u64,
    ids: *const u32,
    len: usize,
    model: *mut *mut Tokenizer,
    state: *mut *mut c_char,
) -> *mut c_char {
    boundary(|| {
        let text = CStr::from_ptr(name).to_str()?;
        let tokenizer = if size == 0 {
            let mut loaded = Tokenizer::from_bytes(text.as_bytes())?;
            // Appended base tokens retain their own symbol without changing learned IDs.
            let mut additions = Vec::new();
            for id in 0..base {
                let piece = symbol(id)?.to_string();
                if loaded.token_to_id(&piece).is_none() {
                    additions.push(tokenizers::AddedToken::from(piece, false));
                }
            }
            loaded.add_tokens(&additions);
            loaded
        } else {
            train(
                text,
                size,
                base,
                special,
                limit,
                unknown,
                min_frequency,
                if len == 0 {
                    &[]
                } else {
                    std::slice::from_raw_parts(ids, len)
                },
            )?
        };
        let mut expansions = Vec::new();
        for id in 0..tokenizer.get_vocab_size(true) {
            let piece = tokenizer
                .id_to_token(id as u32)
                .ok_or("Invalid learned ID")?;
            let row = piece
                .chars()
                .map(|ch| {
                    (ch as u32)
                        .checked_sub(33)
                        .filter(|&v| v < base)
                        .ok_or("Invalid model alphabet")
                })
                .collect::<Result<Vec<_>, _>>()?;
            expansions.push((piece, row));
        }
        let data = serde_json::to_string(&(tokenizer.to_string(false)?, expansions))?;
        *state = CString::new(data)?.into_raw();
        *model = Box::into_raw(Box::new(tokenizer));
        Ok(())
    })
}

/// Output capacity equals input length because each input symbol is one base ID.
#[no_mangle]
pub unsafe extern "C" fn mt_model_encode(
    model: *const Tokenizer,
    ids: *const u32,
    len: usize,
    out: *mut u32,
    written: *mut usize,
) -> *mut c_char {
    boundary(|| {
        let mut count = 0;
        for word in words(std::slice::from_raw_parts(ids, len), 0)? {
            let encoding = (*model).encode(word, false)?;
            let result = encoding.get_ids();
            if count + result.len() > len {
                return Err("Unexpected learned sequence length".into());
            }
            std::ptr::copy_nonoverlapping(result.as_ptr(), out.add(count), result.len());
            count += result.len();
        }
        *written = count;
        Ok(())
    })
}
#[no_mangle]
pub unsafe extern "C" fn mt_model_free(model: *mut Tokenizer) {
    drop(Box::from_raw(model));
}
#[no_mangle]
pub unsafe extern "C" fn mt_string_free(text: *mut c_char) {
    drop(CString::from_raw(text));
}
