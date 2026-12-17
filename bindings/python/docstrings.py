"""Generate nanobind documentation constants from the public Doxygen XML."""

import json
from pathlib import Path
from xml.etree import ElementTree as ET

docs = {}
for path in sorted(Path("xml").glob("*miditok*.xml")):
    # The input is the build's own Doxygen output.
    compound = ET.parse(path).find("compounddef")  # noqa: S314
    if compound is None or compound.get("kind") not in {"class", "struct", "namespace"}:
        continue
    name = compound.findtext("compoundname", "").split("::")[-1]
    for node in [compound, *compound.findall(".//memberdef[@kind='function']")]:
        key = name if node is compound else f"{name}_{node.findtext('name')}"
        paragraphs = [
            "".join(paragraph.itertext()).strip()
            for section in ("briefdescription", "detaileddescription")
            for paragraph in node.findall(f"{section}/para")
        ]
        if paragraphs:
            docs[key] = json.dumps("\n\n".join(paragraphs))

Path("docstrings.h").write_text(
    "namespace docs {\n"
    + "".join(f"constexpr auto {key} = {doc};\n" for key, doc in docs.items())
    + "}\n",
    encoding="utf-8",
)
