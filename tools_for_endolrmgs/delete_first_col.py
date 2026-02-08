from pathlib import Path
import shutil

def delete_first_column(txt_path: str, backup: bool = True) -> None:
    p = Path(txt_path)
    if not p.is_file():
        raise FileNotFoundError(f"File not found: {p}")
    if backup:
        shutil.copy2(p, p.with_suffix(p.suffix + ".bak"))

    lines = p.read_text().splitlines()
    out_lines = []
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("//") or stripped.startswith("#"):
            out_lines.append(line)
            continue
        parts = stripped.split()
        if len(parts) > 1:
            # Drop first token (index)
            new_line = " ".join(parts[1:])
            out_lines.append(new_line)
        else:
            # Leave line unchanged if it cannot be split
            out_lines.append(line)
    p.write_text("\n".join(out_lines) + "\n")

def main():
    # Adjust path if needed
    file_path = "/workspace/datasets/endolrm_dataset/stereomis/p2_4_new/camera_poses.txt"
    delete_first_column(file_path)

if __name__ == "__main__":
    main()
