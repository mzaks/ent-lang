#!/usr/bin/env python3
"""Install a trusted local Linux SDK archive under ~/.local."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile


def install(archive, prefix):
    checksum = Path(str(archive) + ".sha256").read_text().split()[0]
    with archive.open("rb") as source:
        digest = hashlib.sha256()
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
        if digest.hexdigest() != checksum:
            raise SystemExit("SDK checksum mismatch. Download the archive and checksum again.")
        if not hasattr(tarfile, "data_filter"):
            raise SystemExit("Update Python 3 to a security release with tarfile.data_filter.")
        base = prefix / "share/ent-lang"
        versions = base / "versions"
        commands = prefix / "bin"
        for path in (commands, versions):
            path.mkdir(parents=True, exist_ok=True)
        links = {commands / name: base / "current/bin" / name
                 for name in ("ent", "ent-lsp")}
        for link, target in links.items():
            if os.path.lexists(link) and (not link.is_symlink() or os.readlink(link) != str(target)):
                raise SystemExit(f"Refusing to replace {link}. Choose another --prefix.")
        release = versions / checksum
        with tempfile.TemporaryDirectory(dir=base) as tmp:
            stage = Path(tmp)
            if not release.exists():
                source.seek(0)
                with tarfile.open(fileobj=source, mode="r:gz") as bundle:
                    bundle.extractall(stage, filter="data")
                sdk, = stage.iterdir()
                if not sdk.is_dir() or sdk.is_symlink():
                    raise SystemExit("Expected one SDK folder")
                subprocess.run([sdk / "bin/ent", "doctor"], check=True)
                sdk.rename(release)
            # Switch both commands together, keeping old OpenMP paths valid.
            pointer = stage / "active"
            pointer.symlink_to(release)
            pointer.replace(base / "current")
            for link, target in links.items():
                if not link.is_symlink():
                    link.symlink_to(target)
    print(f"Installed ent-lang in {commands}")
    if str(commands) not in os.get_exec_path():
        import shlex
        print(f'export PATH={shlex.quote(str(commands))}:"$PATH"')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--prefix", type=Path, default=Path.home() / ".local")
    args = parser.parse_args()
    try:
        install(args.archive, args.prefix.resolve())
    except (OSError, tarfile.TarError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"Installation failed: {error}")
