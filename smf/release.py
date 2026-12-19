"""Dispatch model releases through the transport declared by the registry."""
import subprocess

from smf import report


def evidence_problem(target):
    """Why a fuel_moisture-style candidate may not be released, or None. The check ties the saved head-to-head report to the
    EXACT model being published (by checksum): a report for a different candidate, or none at all, is not evidence."""
    from pipeline.headtohead import FAMILIES
    if target.release != "assets" or target.model_type not in FAMILIES:
        return None                                  # families without a head-to-head adapter are not gated on one yet
    from models.versioning import get_model_entry
    from pipelines.publish_release import head_to_head_evidence
    beta = get_model_entry(target.model_type).get("beta")
    if not beta:
        return None                                  # publish() reports "no beta candidate" itself
    evidence = head_to_head_evidence(target.model_type, beta.get("sha256"))
    if evidence is None:
        return ("there is no head-to-head report for this exact model (the saved one, if any, was written for a different "
                f"candidate). Run the Compare step: smf run {target.model_type} --stage evaluate")
    return None


def release(target, args):
    if target is None or not target.release:
        print(f"No release transport for {args.model!r}. See smf list.")
        return 2
    if target.release == "assets" and (args.archive_only or args.rebuild or args.out):
        print("--archive-only, --rebuild, and --out require an archive model.")
        return 2
    if target.release == "archive" and args.version:
        print("Archive versions are derived from the packaged model and its content.")
        return 2

    summary = report.summarize(target)
    if summary:
        report.print_one(summary)
        if summary["overall_pass"] is False and not args.allow_failed:
            print("Release blocked by the scorecard. Use --allow-failed to override.")
            return 1
    else:
        print("No scorecard available for this candidate.")

    problem = evidence_problem(target)
    if problem and not args.allow_failed:
        print(f"Release blocked: {problem}")
        print("Use --allow-failed to override (not recommended).")
        return 1

    try:
        if target.release == "assets":
            from pipelines.publish_release import publish
            result = publish(target.model_type, version=args.version, repo=args.repo, dry_run=getattr(args, "dry_run", False))
            if result and result.get("dry_run"):
                return 0
            if result:
                try:
                    from pipeline import model_ledger
                    model_ledger.note_published(target.model_type, result.get("identity"), result["tag"])
                except Exception as error:  # noqa: BLE001 - the release itself succeeded; the ledger catches up on the next sync
                    print(f"(model ledger not updated: {error})")
                print()
                print(f"Next: import it on the server (Admin > Models > Import from GitHub Release) with the tag  {result['tag']}")
        else:
            from fire_escape.publish import main
            options = []
            if args.repo:
                options.extend(["--repo", args.repo])
            if args.out:
                options.extend(["--out", str(args.out)])
            if args.archive_only:
                options.append("--archive-only")
            if args.rebuild:
                options.append("--rebuild")
            return main(options)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"Release failed: {error}")
        return 1
    return 0
