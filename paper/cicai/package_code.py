"""Collect only the experiment sources, tests and reproduction instructions."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


def package(root: Path, output: Path) -> None:
    files = [root / f for f in ("build.sh", "run_tests.sh", "requirements.txt")]
    for folder in [*(f"round{i}" for i in range(4, 14)), "tests"]:
        # Keep the original paper attachment independent of the new experiment.
        files.extend(p for p in (root / folder).iterdir()
                     if p.suffix in {".cpp", ".py"}
                     and not p.name.startswith("test_round15"))
    files.extend(root / p for p in ["round11/fetch.sh", "round11/run.sh", "round12/run.sh"])
    files.extend((root / "round13").glob("*.sh"))
    files.extend((root / "round13").glob("*.md"))
    files.extend(root / f"round{i}/README.md" for i in (11, 12))
    with ZipFile(output, "w") as archive:
        for path in sorted(files):
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Expected a regular source file: {path.name}")
            data = path.read_bytes()
            if any(key in data for key in (b"/home/", b"/Users/", b".git/config", b"@gmail.com")):
                raise ValueError(f"Check source for identifying information: {path.name}")
            name = path.relative_to(root).as_posix()
            if name == "round13/PLAN.md":
                data = data.replace(b", based on de55f57", b"")
            if path == root / "round12/README.md":
                index = ZipInfo(path.name)
                index.external_attr = 0o100644 << 16
                guide = b"See round13/README.md for compression and diffusion experiments.\n\n"
                archive.writestr(index, guide + data, compress_type=ZIP_DEFLATED)
            info = ZipInfo(name)
            info.external_attr = (0o100755 if path.suffix == ".sh" else 0o100644) << 16
            archive.writestr(info, data, compress_type=ZIP_DEFLATED)


if __name__ == "__main__":
    package(Path("../.."), Path("_build/anonymous-code.zip"))
