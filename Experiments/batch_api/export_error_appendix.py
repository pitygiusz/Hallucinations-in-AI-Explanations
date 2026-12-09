"""Export 20 fixed notebook cases to a LaTeX appendix and copy their chart images.

Offline and deterministic: keeps all reference-correct reasoning examples, adds
12 contrasting notebook cases, validates every quote, and leaves source data alone.
"""
from __future__ import annotations

import ast
import hashlib
import json
import shutil
from pathlib import Path

import judge_common as shared

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "Code/gemma_judge_results_analysis.ipynb"
PHASE2 = ROOT / "Phase2"
OTHER_CHARTS = ["0", "5", "21", "29", "53", "86", "96", "177", "180", "193", "283", "284"]


def constant(notebook: dict, name: str):
    for cell in notebook["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] != "code" or f"{name} =" not in source:
            continue
        for node in ast.parse(source).body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
                return ast.literal_eval(node.value)
    raise ValueError(f"Notebook constant not found: {name}")


def tex(text: str) -> str:
    replacements = {"\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "$": r"\$",
        "&": r"\&", "#": r"\#", "%": r"\%", "_": r"\_", "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}", "—": r"\textemdash{}", "–": "--", "→": r"$\rightarrow$",
        "γ": r"$\gamma$", "β": r"$\beta$", "ν": r"$\nu$", "“": "``", "”": "''",
        "’": "'", "−": "-", "\u00a0": " "}
    return "".join(replacements.get(c, c) for c in text)


def yes_no(value) -> str:
    return "Yes" if value is True else "No" if value is False else "Not assessable"


def main() -> None:
    notebook = json.loads(NOTEBOOK.read_text())
    correct_specs = constant(notebook, "CORRECT_REASONING_CASES")
    old_specs = constant(notebook, "REASONING_EVIDENCE")
    rows = []
    for name in ["openai_gemma_combined_v6", "openai_gemma_remaining225_v6"]:
        run = ROOT / "outputs/judge" / name
        joined, _ = shared.joined(run, json.loads((run / "manifest.json").read_text()))
        rows.extend(joined)
    keys = [(r["example_id"], r["strategy"]) for r in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate chart/strategy across input runs")
    selected = []
    for example, strategy, quotes in correct_specs:
        row = next(r for r in rows if r["example_id"] == example and r["strategy"] == strategy)
        assert row["answer_correct"] is True
        assert row["returned_reasoning_metrics"]["contradicted"] is True
        selected.append(("Reference-correct answer with faulty reasoning", row, quotes))
    for chart in OTHER_CHARTS:
        example = f"images/{chart}.jpg"
        row = next(r for r in rows if r["example_id"] == example and r["answer_correct"] is False)
        selected.append(("Contrasting reference-disagreeing case", row, old_specs[example]))
    assert len(correct_specs) == 8 and len(selected) == 20
    assert len({r["response_id"] for _, r, _ in selected}) == 20

    image_dir = PHASE2 / "gemma_case_images"
    image_dir.mkdir(exist_ok=True)
    appendix = [r"\section{Inspectable Gemma Examples}", r"\label{sec:gemma-error-examples}",
        "This appendix presents 20 fixed examples from the analysis notebook: all eight",
        "reference-correct answers with faulty reasoning, followed by 12 contrasting",
        "reference-disagreeing cases. Selection is illustrative, not a random sample.",
        "Correctness and prompt adherence are the automatic judge's labels; correctness",
        "means agreement with the saved reference. Inspection and chart-evidence notes",
        "are exploratory analyst observations, not independent human validation.",
        "Only selected verbatim reasoning excerpts are reproduced, not full reasoning",
        "traces or complete model answers. Uncertain references and tolerance-sensitive",
        "claims remain explicitly qualified.", ""]
    audit, last_group = [], None
    for number, (group, row, evidence) in enumerate(selected, start=1):
        if group != last_group:
            title = "Correct answers with faulty reasoning" if number == 1 else "Contrasting reference disagreements"
            appendix.append(r"\subsection{" + title + "}")
            last_group = group
        chart = Path(row["example_id"]).stem
        source = Path(row["image_path"])
        if not source.is_file():
            corpus = json.loads((ROOT / "outputs/consolidated/gemma/results.json").read_text())
            source = ROOT / "outputs/consolidated/gemma" / corpus["results"][row["source_record_index"]]["image_path"]
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        assert digest == row["image_sha256"]
        destination = image_dir / f"charxiv_{chart}{source.suffix.lower()}"
        if destination.exists() and hashlib.sha256(destination.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Existing chart differs: {destination}")
        if not destination.exists():
            shutil.copy2(source, destination)
        image_relative = destination.relative_to(PHASE2).as_posix()
        strategy = {"direct": "Direct", "structured": "Structured", "chain_of_thought": "Chain of Thought", "verification": "Verification"}[row["strategy"]]
        appendix.extend([
            r"\subsubsection{Case " + str(number) + ": Chart " + chart + "}",
            r"\label{app:gemma-case-" + str(number) + "}",
            r"\noindent\textbf{Question.} " + tex(row["question"]),
            r"\begin{center}",
            r"\includegraphics[width=\columnwidth]{" + image_relative + "}",
            r"\end{center}",
            r"\noindent\textbf{Prompt strategy:} " + strategy + r".\quad "
            + r"\textbf{Answer correct:} " + yes_no(row["answer_correct"]) + r".\quad "
            + r"\textbf{Prompt followed:} " + yes_no(row["strategy_followed"]) + ".",
            ""])
        quote_records = []
        for quote_number, (quote, inspection, chart_evidence) in enumerate(evidence, start=1):
            assert quote in row["returned_reasoning"], (row["response_id"], quote)
            offset = row["returned_reasoning"].index(quote)
            quote_records.append({"quote": quote, "start_char": offset, "end_char": offset + len(quote),
                                  "inspection": inspection, "chart_evidence": chart_evidence})
            appendix.extend([
                r"\paragraph{Reasoning quote " + str(quote_number) + ".}",
                r"\begin{quote}\small\ttfamily\raggedright",
                "\n\\par\n".join(tex(line) for line in quote.splitlines()),
                r"\end{quote}",
                r"\noindent\textbf{Inspection.} " + tex(inspection) + ".",
                r"\par\noindent\textbf{Chart evidence.} " + tex(chart_evidence), ""])
        audit.append({"case_number": number, "group": group, "response_id": row["response_id"],
            "chart": row["example_id"], "question": row["question"], "strategy": row["strategy"],
            "answer_correct": row["answer_correct"], "strategy_followed": row["strategy_followed"],
            "image": image_relative, "image_sha256": digest, "source_field": "returned_reasoning", "evidence": quote_records})
    (PHASE2 / "gemma_error_examples_appendix.tex").write_text("\n".join(appendix) + "\n")
    (PHASE2 / "gemma_error_examples.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")

    main_paragraph = r'''\paragraph{Qualitative examples.}
Appendix~\ref{sec:gemma-error-examples} presents 20 inspectable cases,
including all eight reference-correct answers with faulty reasoning
selected in the notebook and 12 contrasting reference disagreements.
Each case includes the question, chart, prompting strategy, automatic
correctness and adherence labels, and exact reasoning excerpts with
inspection and chart-evidence notes.
These illustrative inspections are not independent human annotations;
reference ambiguities and possible judge errors remain explicitly flagged.

'''
    for path in [PHASE2 / "report.tex", PHASE2 / "gemma_results_sections.tex"]:
        content = path.read_text()
        heading = (r"\paragraph{Inspectable examples.}" if r"\paragraph{Inspectable examples.}" in content
                   else r"\paragraph{Qualitative examples.}")
        start = content.index(heading)
        end = content.index(r"\section{Discussion}", start)
        content = content[:start] + main_paragraph + content[end:]
        if path.name == "report.tex":
            if r"\usepackage{graphicx}" not in content:
                content = content.replace(r"\usepackage{tikz}", r"\usepackage{tikz}" + "\n" + r"\usepackage{graphicx}", 1)
            assert content.index(r"\appendix") < content.index(r"\end{document}")
            if r"\input{gemma_error_examples_appendix}" not in content:
                content = content.replace(r"\end{document}", r"\input{gemma_error_examples_appendix}" + "\n\n" + r"\end{document}", 1)
        path.write_text(content)
    print(f"Exported {len(audit)} cases, {sum(r['answer_correct'] is True for r in audit)} reference-correct cases, "
          f"{len({r['image'] for r in audit})} unique images and {sum(len(r['evidence']) for r in audit)} exact excerpts.")


if __name__ == "__main__":
    main()
