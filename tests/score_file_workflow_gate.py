"""Score complete workflows in a combined eval_file_workflows transcript."""

import argparse
import json
from pathlib import Path


VOICE_PARTS = {"write_draft", "replace_after_occurrence_error", "assemble_release", "verify_release", "archive_release"}
REGEX_PARTS = {"regex_confirm_or_correct", "regex_report", "regex_archive"}
VOICE_TRIALS = {"folder-first", "goal-first", "matched-espeak", "path-first"}
REGEX_TRIALS = {"regex-unclosed": 2, "regex-fields": 3, "regex-broad": 3, "regex-escaping": 3}


def score(path):
    trials = {}
    current = None
    for line in path.read_text().splitlines():
        if line.startswith("TRIAL "):
            current = line.split()[1]
            if current in trials:
                raise ValueError(f"duplicate trial: {current}")
            trials[current] = {}
        elif current and line.startswith("{"):
            item = json.loads(line)
            if "step" in item:
                trials[current][item["step"]] = item

    def passes(name, steps, required, modality, failure=None):
        if name not in trials:
            return None
        if any(key in steps and (steps[key]["passed"] is not True or steps[key]["input"] != modality)
               for key in required):
            return False
        if not required.issubset(steps):
            return None
        if failure is not None:
            first = steps.get("regex_compile_and_repair", {})
            return any(call["tool"] == "shell" and call["exit_code"] == failure
                       for call in first.get("calls", []))
        return True

    groups = {
        "spoken_file": {name: passes(name, trials.get(name, {}), VOICE_PARTS, "speech")
                        for name in sorted(VOICE_TRIALS)},
        "regex_repair": {name: passes(name, trials.get(name, {}), REGEX_PARTS, "text", failure)
                         for name, failure in REGEX_TRIALS.items()},
    }
    return {
        group: {"passes": sum(value is True for value in results.values()), "total": len(results),
                "completed": sum(value is not None for value in results.values()), "trials": results}
        for group, results in groups.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    result = score(parser.parse_args().log)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if all(group["completed"] == group["total"] and group["passes"] * 4 >= group["total"] * 3
                              for group in result.values()) else 1)
