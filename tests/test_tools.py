import subprocess
import sys
from pathlib import Path

TOOL = Path(__file__).resolve().parent.parent / "tools" / "safe_rename.py"


def test_files_inside_renamed_folders(tmp_path):
    (tmp_path / "bad dir" / "in ner").mkdir(parents=True)
    (tmp_path / "bad dir" / "in ner" / "a b.txt").write_text("x")
    done = subprocess.run([sys.executable, str(TOOL), str(tmp_path), "--rename-dirs"], capture_output=True, text=True)
    assert "successfully" in done.stdout
    assert sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*")) == \
        ["bad_dir", "bad_dir/in_ner", "bad_dir/in_ner/a_b.txt"]
