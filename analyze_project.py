"""
analyze_project.py — measures your actual RAG-System project and produces
real plots + a written report. No fabricated numbers: everything here is
computed from your live ChromaDB, your running backend, and Ollama itself.

REQUIREMENTS (install once):
    pip install matplotlib requests psutil

BEFORE RUNNING:
    1. Make sure python3 main.py is running in another terminal (needed for
       the latency benchmark — the archive/model sections work without it).
    2. Make sure Ollama is running with your models loaded.

RUN:
    python3 analyze_project.py

OUTPUT:
    analysis_output/
        chunks_per_course.png
        chunk_length_distribution.png
        latency_per_query.png
        model_memory.png
        PERFORMANCE_ANALYSIS.md   <- the actual "separate file" with real numbers
"""

import json
import os
import statistics
import subprocess
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # write PNGs directly, no GUI window needed
import matplotlib.pyplot as plt

try:
    import requests
except ImportError:
    requests = None

try:
    import chromadb
except ImportError:
    chromadb = None

# ---------------------------------------------------------------------------
# CONFIG — edit these to match your setup
# ---------------------------------------------------------------------------
BACKEND_URL = "http://127.0.0.1:8000"
CHROMA_PATH = str(Path.home() / "Documents" / "RAG-System-Data" / "chroma_db")
OUTPUT_DIR = Path("analysis_output")

# Add real questions from your own archive here for a more meaningful benchmark
TEST_QUERIES = [
    "what courses do I have",
    "what is the fourier transform",
    "explain the difference between DSB and SSB modulation",
    "what does my systems programming course cover",
    "summarize the microprocessors systems material",
]

# Set True to replace real course names with generic labels (Course 1, Course 2...)
# in the chunks-per-course chart — useful for sharing publicly without exposing
# your actual course names.
ANONYMIZE_COURSE_NAMES = False

DARK_BG = "#0f172a"
ACCENT = "#38bdf8"
ACCENT2 = "#f59e0b"

plt.rcParams.update({
    "figure.facecolor": DARK_BG,
    "axes.facecolor": DARK_BG,
    "axes.edgecolor": "#334155",
    "axes.labelcolor": "#e2e8f0",
    "text.color": "#e2e8f0",
    "xtick.color": "#94a3b8",
    "ytick.color": "#94a3b8",
    "grid.color": "#1e293b",
    "font.size": 10,
})


# ---------------------------------------------------------------------------
# 1. Archive stats — directly from ChromaDB, no backend needed
# ---------------------------------------------------------------------------
def analyze_archive():
    if chromadb is None:
        print("  chromadb not installed — skipping archive analysis. pip install chromadb")
        return None

    if not os.path.exists(CHROMA_PATH):
        print(f"  No database found at {CHROMA_PATH} — run ingest.py first.")
        return None

    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_or_create_collection("course_notes")
    data = collection.get(include=["metadatas", "documents"])

    metadatas = data["metadatas"]
    documents = data["documents"]

    chunks_per_course = {}
    files_per_course = {}
    for m in metadatas:
        course = m.get("course", "Uncategorized")
        source = m.get("source", "unknown")
        chunks_per_course[course] = chunks_per_course.get(course, 0) + 1
        files_per_course.setdefault(course, set()).add(source)

    chunk_lengths = [len(d) for d in documents]

    return {
        "total_chunks": len(documents),
        "total_files": sum(len(v) for v in files_per_course.values()),
        "chunks_per_course": chunks_per_course,
        "files_per_course": {k: len(v) for k, v in files_per_course.items()},
        "chunk_lengths": chunk_lengths,
    }


def plot_chunks_per_course(stats, output_dir):
    # Sort largest to smallest — reads better either way, anonymized or not
    sorted_items = sorted(stats["chunks_per_course"].items(), key=lambda x: x[1], reverse=True)

    if ANONYMIZE_COURSE_NAMES:
        courses = [f"Course {i+1}" for i in range(len(sorted_items))]
    else:
        courses = [c for c, _ in sorted_items]
    counts = [n for _, n in sorted_items]

    fig, ax = plt.subplots(figsize=(9, max(3, len(courses) * 0.5)))
    ax.barh(courses[::-1], counts[::-1], color=ACCENT)
    ax.set_xlabel("Number of chunks")
    ax.set_title("Indexed chunks per course")
    fig.tight_layout()
    fig.savefig(output_dir / "chunks_per_course.png", dpi=150)
    plt.close(fig)


def plot_chunk_length_distribution(stats, output_dir):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(stats["chunk_lengths"], bins=20, color=ACCENT2, edgecolor=DARK_BG)
    ax.set_xlabel("Chunk length (characters)")
    ax.set_ylabel("Count")
    ax.set_title("Chunk size distribution")
    fig.tight_layout()
    fig.savefig(output_dir / "chunk_length_distribution.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 2. Latency benchmark — needs main.py running
# ---------------------------------------------------------------------------
def benchmark_latency(queries):
    if requests is None:
        print("  requests not installed — skipping latency benchmark. pip install requests")
        return None

    try:
        requests.get(f"{BACKEND_URL}/health", timeout=3)
    except Exception:
        print(f"  Backend not reachable at {BACKEND_URL} — start `python3 main.py` first. Skipping latency benchmark.")
        return None

    results = []
    for q in queries:
        print(f"  Timing: \"{q}\"")
        start = time.time()
        try:
            resp = requests.post(
                f"{BACKEND_URL}/chat",
                json={"messages": [{"role": "user", "content": q}]},
                timeout=120,
            )
            elapsed = time.time() - start
            reply_len = len(resp.json().get("reply", ""))
            results.append({"query": q, "latency_s": elapsed, "reply_chars": reply_len})
        except Exception as e:
            print(f"    Failed: {e}")
    return results


def plot_latency(results, output_dir):
    labels = [r["query"][:30] + ("…" if len(r["query"]) > 30 else "") for r in results]
    latencies = [r["latency_s"] for r in results]
    avg = statistics.mean(latencies)

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(range(len(labels)), latencies, color=ACCENT)
    ax.axhline(avg, color=ACCENT2, linestyle="--", label=f"Average: {avg:.1f}s")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("Response time (seconds)")
    ax.set_title("End-to-end /chat latency per query")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "latency_per_query.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 3. Model memory — real numbers straight from `ollama ps`
# ---------------------------------------------------------------------------
def get_ollama_model_memory():
    try:
        out = subprocess.run(["ollama", "ps"], capture_output=True, text=True, timeout=10)
        lines = out.stdout.strip().split("\n")
        if len(lines) <= 1:
            print("  No models currently loaded in Ollama (ask it something first, then re-run).")
            return None
        models = []
        for line in lines[1:]:
            parts = line.split()
            if len(parts) >= 3:
                name = parts[0]
                size = parts[2] + (parts[3] if len(parts) > 3 and "B" in parts[3] and "GB" not in parts[2] else "")
                models.append({"name": name, "size_raw": " ".join(parts[2:4])})
        return models
    except FileNotFoundError:
        print("  `ollama` command not found — is it installed and on your PATH?")
        return None
    except Exception as e:
        print(f"  Couldn't read ollama ps: {e}")
        return None


def plot_model_memory(models, output_dir):
    names = [m["name"] for m in models]
    # Parse the raw size strings ollama ps prints, e.g. "4.7 GB"
    sizes = []
    for m in models:
        raw = m["size_raw"].upper().replace("GB", "").strip()
        try:
            sizes.append(float(raw))
        except ValueError:
            sizes.append(0)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(names, sizes, color=ACCENT2)
    ax.set_ylabel("Memory (GB)")
    ax.set_title("Loaded Ollama model memory footprint")
    fig.tight_layout()
    fig.savefig(output_dir / "model_memory.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Report generation — real numbers only, nothing invented
# ---------------------------------------------------------------------------
def generate_report(archive_stats, latency_results, models, output_dir):
    lines = ["# Project Performance Analysis\n"]
    lines.append(f"_Generated {time.strftime('%Y-%m-%d %H:%M')} by analyze_project.py — all numbers below are measured, not estimated._\n")

    lines.append("## Archive\n")
    if archive_stats:
        lines.append(f"- **Total indexed chunks:** {archive_stats['total_chunks']}")
        lines.append(f"- **Total files:** {archive_stats['total_files']}")
        lines.append(f"- **Courses:** {len(archive_stats['chunks_per_course'])}")
        lines.append(f"- **Average chunk length:** {statistics.mean(archive_stats['chunk_lengths']):.0f} characters\n")
        lines.append("![Chunks per course](chunks_per_course.png)\n")
        lines.append("![Chunk length distribution](chunk_length_distribution.png)\n")
    else:
        lines.append("_Not available — see console output above for why._\n")

    lines.append("## Latency\n")
    if latency_results:
        latencies = [r["latency_s"] for r in latency_results]
        lines.append(f"- **Average response time:** {statistics.mean(latencies):.2f}s")
        lines.append(f"- **Fastest:** {min(latencies):.2f}s")
        lines.append(f"- **Slowest:** {max(latencies):.2f}s")
        lines.append(f"- **Queries tested:** {len(latency_results)}\n")
        lines.append("Note: each request involves two LLM calls (query rewrite + answer "
                      "generation), so this reflects that full round trip, not raw model "
                      "inference speed alone.\n")
        lines.append("![Latency per query](latency_per_query.png)\n")
    else:
        lines.append("_Not available — backend wasn't running during this analysis. "
                      "Start `python3 main.py` and re-run this script to include it._\n")

    lines.append("## Model memory\n")
    if models:
        for m in models:
            lines.append(f"- **{m['name']}:** {m['size_raw']}")
        lines.append("")
        lines.append("![Model memory](model_memory.png)\n")
    else:
        lines.append("_Not available — see console output above for why._\n")

    report_path = output_dir / "PERFORMANCE_ANALYSIS.md"
    report_path.write_text("\n".join(lines))
    print(f"\nReport written to {report_path}")


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    print("Analyzing archive...")
    archive_stats = analyze_archive()
    if archive_stats:
        plot_chunks_per_course(archive_stats, OUTPUT_DIR)
        plot_chunk_length_distribution(archive_stats, OUTPUT_DIR)

    print("\nBenchmarking latency (this sends real questions to your backend)...")
    latency_results = benchmark_latency(TEST_QUERIES)
    if latency_results:
        plot_latency(latency_results, OUTPUT_DIR)

    print("\nChecking Ollama model memory...")
    models = get_ollama_model_memory()
    if models:
        plot_model_memory(models, OUTPUT_DIR)

    generate_report(archive_stats, latency_results, models, OUTPUT_DIR)
    print(f"\nDone. Check the {OUTPUT_DIR}/ folder for plots and the report.")


if __name__ == "__main__":
    main()