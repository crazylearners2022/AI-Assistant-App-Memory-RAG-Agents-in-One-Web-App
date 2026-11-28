import re, sys
from pathlib import Path
root = Path("/workspace/video8-app")
tpl = (root / "tools" / "pack_template.md").read_text(encoding="utf-8")

def sub(m):
    path, a, b = m.group(1), m.group(2), m.group(3)
    lines = (root / path).read_text(encoding="utf-8").splitlines()
    if a:
        lines = lines[int(a) - 1:int(b)]
    lang = {"py": "python", "txt": "text", "toml": "toml", "md": "markdown"}.get(path.rsplit(".", 1)[-1], "text")
    return "```" + lang + "\n# " + path + "\n" + "\n".join(lines) + "\n```"

out = re.sub(r"@@FILE (\S+)(?: (\d+) (\d+))?@@", sub, tpl)
(root / "VIDEO8_PACK.md").write_text(out, encoding="utf-8")
print(len(out.split()), "words")
