# Present the recorded feedback, review decisions and hidden-test scores in sequence.
"""Replay two saved HumanEval+ cases and the final results."""

import argparse
import json
from pathlib import Path


# Show how two reviews responded to the same incorrect expected character count.
def show_case_16(case):
    print("Case 1 | HumanEval/16 | count_distinct_characters")
    print("\nShared initial function")
    print(case["initial"])
    print('\nVisible report shown to D and E (expected output for "" changed from 0 to 1)')
    print(case["report"])
    for condition, response in case["responses"].items():
        print(f"\nSaved response from {condition}")
        print(response)
    print("\nBoth revisions kept the same calculation: count distinct lowercase characters.")
    print(f'Hidden EvalPlus tests passed: {case["hidden"]["D"]} in every condition.')


# Compare the self-review regression with the other conditions on nested parentheses.
def show_case_6(case):
    print("Case 2 | HumanEval/6 | parse_nested_parens")
    print("\nShared initial function")
    print(case["initial"])
    print("\nSaved response from B (self-review without test feedback)")
    print(case["response_b"])
    print("\nIdentical saved response from C, D, and E")
    print(case["response_cde"])
    hidden = case["hidden"]
    print("\nB reset the depth on each opening parenthesis. C, D, and E reproduced")
    print("the initial program exactly, even though each returned REVISION.")
    print(f'Hidden EvalPlus tests passed: A {hidden["A"]}, B {hidden["B"]}, '
          f'C {hidden["C"]}, D {hidden["D"]}, E {hidden["E"]}.')


# Display whole-task pass rates alongside repairs and revision counts.
def show_summary(rows):
    print("Final evaluation | 20 tasks")
    print()

    def print_row(cells):
        print("{:<9} {:>12} {:>7} {:>11} {:>13} {:>19}".format(*cells))

    print_row(("Condition", "Pass rate", "Repairs", "Regressions", "REVISE/KEEP",
               "Changed/Unchanged"))
    for row in rows:
        passed, total = row["passed"], row["total"]
        pass_rate = f"{passed}/{total} ({passed / total:.0%})"
        actions = ("--" if row["revise"] is None
                   else f'{row["revise"]}/{row["keep"]}')
        changes = f'{row["structural_changes"]}/{row["unchanged"]}'
        print_row((row["condition"], pass_rate, row["repairs"], row["regressions"],
                   actions, changes))
    print("\nA uses the initial program with no review. Pass rate is by whole task.")
    print("Changed counts recorded structural revisions, including refactors.")
    print("Unchanged includes exact and AST-equivalent no-op revisions.")


# Load the bundled cases and optionally pause between sections.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-pause", action="store_true",
                        help="show all sections without waiting for Enter")
    args = parser.parse_args()
    path = Path(__file__).with_name("demo_samples.json")
    samples = json.loads(path.read_text(encoding="utf-8"))

    show_case_16(samples["case_16"])
    if not args.no_pause:
        input("\nPress Enter to continue to Case 2.")
    print()
    show_case_6(samples["case_6"])
    if not args.no_pause:
        input("\nPress Enter to continue to the final results.")
    print()
    show_summary(samples["summary"])


if __name__ == "__main__":
    main()
