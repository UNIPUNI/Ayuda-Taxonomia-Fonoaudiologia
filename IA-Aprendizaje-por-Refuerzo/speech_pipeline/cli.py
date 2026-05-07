from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    from .batch_processor import process_folder
    from .comparador import generate_comparative_report
    from .pipeline import run_pipeline
    from .sessions_db import SessionsDB
except ImportError:  # pragma: no cover
    from batch_processor import process_folder
    from comparador import generate_comparative_report
    from pipeline import run_pipeline
    from sessions_db import SessionsDB


def _build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(description="Clinical speech analysis pipeline CLI.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    analyze_parser = subparsers.add_parser(
        "analyze",
        help="Analyze a single audio file and save the result to outputs/.",
        description="Run the full speech pipeline for one audio file.",
    )
    analyze_parser.add_argument("--audio", required=True, help="Path to the input audio file to analyze.")
    analyze_parser.add_argument("--patient", required=True, help="Patient identifier to store with the session.")
    analyze_parser.add_argument("--session", required=True, help="Session identifier for this analysis.")
    analyze_parser.add_argument(
        "--feedback",
        type=float,
        default=None,
        help="Optional clinician feedback score from 1 to 5 for RL weight updates.",
    )

    batch_parser = subparsers.add_parser(
        "batch",
        help="Process a folder of audio files recursively.",
        description="Run the speech pipeline across all .wav and .mp3 files in a folder tree.",
    )
    batch_parser.add_argument("--folder", required=True, help="Folder to scan recursively for audio files.")
    batch_parser.add_argument(
        "--feedback-file",
        default=None,
        help="Optional JSON file mapping filename stems to feedback scores.",
    )

    compare_parser = subparsers.add_parser(
        "compare",
        help="Generate a longitudinal comparative report for a patient.",
        description="Compare stored sessions for a patient and generate a narrative summary.",
    )
    compare_parser.add_argument("--patient", required=True, help="Patient identifier to compare across sessions.")
    return parser


def main():
    """Run the CLI entry point."""
    parser = _build_parser()
    args = parser.parse_args()

    if args.command == "analyze":
        result = run_pipeline(
            audio_path=args.audio,
            patient_id=args.patient,
            session_id=args.session,
            feedback_score=args.feedback,
        )
        print("Taxonomy:")
        print(result["taxonomy"])
        print("\nReport Preview:")
        print(result["report"][:300])
        return

    if args.command == "batch":
        feedback_scores = None
        if args.feedback_file:
            feedback_scores = json.loads(Path(args.feedback_file).read_text(encoding="utf-8"))
        summary = process_folder(args.folder, feedback_scores=feedback_scores)
        print(summary.to_string(index=False) if not summary.empty else summary)
        return

    if args.command == "compare":
        db = SessionsDB()
        report = generate_comparative_report(args.patient, db)
        print(report)


if __name__ == "__main__":
    main()
