"""Build JSSP_GNN_RL.ipynb from _dev/notebook.py (percent format) and the tested library in _dev/lib.

Cell markers:  '# %% [markdown]'  markdown cell (lines start with '# ')
               '# %% lib:<name>'   code cell = contents of _dev/lib/<name>.py minus '# nb:skip' lines
               '# %%'              plain code cell
Also writes _dev/flat.py (all code cells concatenated) for end-to-end testing with python.
"""
import pathlib
import nbformat

DEV = pathlib.Path(__file__).resolve().parent
ROOT = DEV.parent


def lib_source(name):
    lines = (DEV / "lib" / f"{name}.py").read_text().splitlines()
    return "\n".join(l for l in lines if "# nb:skip" not in l).strip()


def parse(text):
    cells, kind, buf = [], None, []

    def flush():
        if kind is None:
            return
        body = "\n".join(buf).strip("\n")
        if kind == "md":
            body = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.splitlines())
            cells.append(nbformat.v4.new_markdown_cell(body))
        elif kind.startswith("lib:"):
            cells.append(nbformat.v4.new_code_cell(lib_source(kind[4:])))
        else:
            cells.append(nbformat.v4.new_code_cell(body))

    for line in text.splitlines():
        if line.startswith("# %%"):
            flush()
            tag = line[4:].strip()
            kind = "md" if tag == "[markdown]" else (tag if tag.startswith("lib:") else "code")
            buf = []
        else:
            buf.append(line)
    flush()
    return cells


def main():
    cells = parse((DEV / "notebook.py").read_text())
    nb = nbformat.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    nbformat.write(nb, ROOT / "JSSP_GNN_RL.ipynb")
    flat = "\n\n".join(c.source for c in cells if c.cell_type == "code")
    (DEV / "flat.py").write_text(flat + "\n")
    print(f"wrote {len(cells)} cells")


if __name__ == "__main__":
    main()
