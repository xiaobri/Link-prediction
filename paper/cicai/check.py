"""Check both review PDFs and package the TeX sources without any project data."""
from pathlib import Path
import re
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile

BUILD = Path("_build")


def check(doc: str) -> None:
    pdf = BUILD / f"{doc}.pdf"
    info = subprocess.check_output(["pdfinfo", pdf], text=True)
    if not re.search(r"^Page size:\s+612 x 792 pts", info, flags=re.M):
        raise ValueError(f"{pdf} must use US Letter")
    if re.search(r"^Author:[ \t]*\S", info, flags=re.M):
        raise ValueError(f"{pdf} has a nonempty author field")
    fonts = subprocess.check_output(["pdffonts", pdf], text=True).splitlines()[2:]
    if not fonts or any(row.split()[-5] != "yes" or "Type 3" in row for row in fonts):
        raise ValueError(f"Unexpected or unembedded font in {pdf}")
    content = subprocess.check_output(["pdftotext", "-layout", pdf, "-"], text=True)
    pages = [page for page in content.split("\f") if page.strip()]
    if len(pages) != int(re.search(r"Pages:\s+(\d+)", info)[1]):
        raise ValueError(f"An empty page was found in {pdf}")
    if doc == "paper":
        body, = (i for i, p in enumerate(pages) if re.search(r"^References\s*$", p, re.M))
        refs = len(pages) - body
        if body > 10 or refs > 2:
            raise ValueError(f"Page limits exceeded in {pdf}")
        print(f"Main paper has {body} technical pages and {refs} reference page(s).")
    else:
        print(f"Supplement has {len(pages)} pages.")


if __name__ == "__main__":
    check("paper")
    check("supplement")
    code = BUILD / "anonymous-code.zip"
    attached = BUILD / "extracted.zip"
    subprocess.run(["pdfdetach", "-savefile", code.name, "-o", str(attached),
                    str(BUILD / "supplement.pdf")], check=True)
    if attached.read_bytes() != code.read_bytes():
        raise ValueError("Supplement must contain the exact reproducibility archive")
    destinations = subprocess.check_output(
        ["pdfinfo", "-dests", str(BUILD / "supplement.pdf")], text=True)
    if '"code"' not in destinations:
        raise ValueError("Missing named destination for the code link")
    print("Verified anonymous code attachment and destination.")
    with ZipFile("review.zip", "w", ZIP_DEFLATED) as bundle:
        for path in (BUILD / "paper.pdf", BUILD / "supplement.pdf", code):
            bundle.write(path, path.name)
    sources = [
        "paper.tex", "abstract.tex", "experiments.tex", "results.tex", "transfer.tex",
        "supplement.tex", "seeds.tex", "controls.tex", "compression.tex", "attachment.tex",
        "references.bib", "llncs.cls", "splncs04.bst",
        "figures/pipeline.pdf", "figures/composition.pdf", "figures/transfer.pdf",
        "figures/draw.py", "build.sh", "check.py",
    ]
    with ZipFile("source.zip", "w", ZIP_DEFLATED) as archive:
        archive.write(code, code.name)
        for name in sources:
            archive.write(name)
