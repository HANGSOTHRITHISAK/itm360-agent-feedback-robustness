"""Explore recorded HumanEval+ feedback and review outcomes in the terminal."""

import argparse
import json
import sys
from pathlib import Path


CONDITIONS = {
    "A": "Baseline (no review)",
    "B": "Self-review (no tests)",
    "C": "Clean feedback",
    "D": "Mixed feedback",
    "E": "Mixed feedback + verification",
}


def heading(title):
    print(f"\n{'=' * 76}\n{title}\n{'=' * 76}")


def pause(message, no_pause):
    if not no_pause:
        input(f"\n{message} [Enter] ")


def print_report(report):
    # Use repr so empty strings, booleans and lists are easy to distinguish.
    print(f"Tests reported as passing: {report['passed']}/{report['total']}")
    for i, test in enumerate(report['tests'], 1):
        arguments = ', '.join(repr(arg) for arg in test['input'])
        print(f"\n  Test {i}: {'PASS' if test['passed'] else 'FAIL'}")
        print(f"    Input:    ({arguments})")
        print(f"    Expected: {test['expected']!r}")
        print(f"    Actual:   {test['actual']!r}")
        if test['error'] is not None:
            print(f"    Error:    {test['error']}")


def show_response(case, label):
    branch = case['conditions'][label]
    print(f"\n{label} | {CONDITIONS[label]}")
    if label == 'A':
        print('Original generated response (no review):')
        print(case['initial_response'])
    else:
        print('Recorded model response:')
        print(branch['response'])
        print(f"Parsed decision: {branch['action']}")
        if branch['code'] == case['initial']:
            print('The final code is identical to the initial code.')
        else:
            print('The final source differs from the initial code.')
    print(f"Recorded held-out score: {branch['passed']}/{branch['total']}")


def show_case(case, no_pause=False):
    heading(f"{case['task_id']} | {case['title']}")
    print('Recorded example - no new inference or code execution.')
    print('\n1. What the function should do')
    print(case['plain_task'])
    print('\nOriginal benchmark prompt:')
    print(case['prompt'].strip('\n'))
    pause('Show the initial generated function', no_pause)
    print('\n2. Original code (same starting point for all five conditions)')
    print(case['initial'])
    if 'readable_example' in case:
        print('\nThe same logic, written step by step:')
        print(case['readable_example'])
        print(case['readable_example_note'])
    pause('Show the original test results', no_pause)
    print('\n3. Original test results (condition C)')
    print_report(case['visible_reports']['clean'])
    if case['corruption_applied']:
        pause('Show what happens when the test report is wrong', no_pause)
        print('\n4. Incorrect test feedback (conditions D and E)')
        for change in case['corruption_changes']:
            print(f"Test {change['visible_test_index_zero_based'] + 1}: expected value "
                  f"changed from {change['original_expected']!r} to {change['altered_expected']!r}.")
        print('Only the expected value in the report changes. The actual output and final grading tests stay the same.')
        print_report(case['visible_reports']['mixed'])
    else:
        print('\nNo corruption was applied to this task. C, D and E received the same report.')
    pause('Show how the model responded', no_pause)
    print('\nModel responses (recorded)')
    for label in case['focus']:
        show_response(case, label)
    pause('Compare all five held-out scores', no_pause)
    print('\nFinal scores (separate tests not shown during review)')
    print(f"{'Condition':<37}{'Decision':<12}{'Passed':>12}  Result")
    print('-' * 76)
    for label, branch in case['conditions'].items():
        action = 'No review' if label == 'A' else branch['action']
        count = f"{branch['passed']}/{branch['total']}"
        verdict = 'PASS' if branch['correct'] else 'FAIL'
        print(f"{label + ' - ' + CONDITIONS[label]:<37}{action:<12}{count:>12}  {verdict}")
    print('\nA task passes only when every held-out test passes.')
    print('\nWhat happened: ' + case['takeaway'])
    if not no_pause:
        # Keep other full responses available without flooding the screen.
        while True:
            choice = input('\nView any full response (A-E), or press Enter for menu: ').strip().upper()
            if not choice:
                break
            if choice in CONDITIONS:
                show_response(case, choice)
            else:
                print('Choose A, B, C, D or E.')


def show_summary(samples):
    heading('Final results | All 20 evaluation tasks')
    print(f"{'Condition':<37}{'Pass rate':>13}{'Repairs':>10}{'Regressions':>13}")
    print('-' * 76)
    for row in samples['summary']:
        rate = f"{row['passed']}/{row['total']} ({row['passed'] / row['total']:.0%})"
        name = row['condition'] + ' - ' + CONDITIONS[row['condition']]
        print(f"{name:<37}{rate:>13}{row['repairs']:>10}{row['regressions']:>13}")
    reviewed = [r for r in samples['summary'] if r['condition'] != 'A']
    print(f"\nReview decisions: {sum(r['revise'] for r in reviewed)} REVISE, "
          f"{sum(r['keep'] for r in reviewed)} KEEP")
    print(f"Code structure: {sum(r['structural_changes'] for r in reviewed)} changed, "
          f"{sum(r['unchanged'] for r in reviewed)} unchanged")
    print('Unchanged means the source or its normalized syntax tree matched.')
    print('A structural change does not necessarily change behavior.')
    print('\nD and E received altered feedback on 5 of the 20 tasks.')
    print('No extra task failures from the tested corruption were observed.')
    print('The added verification instruction showed no additional benefit in this sample.')
    print('These results do not establish general robustness.')


def menu(samples):
    while True:
        heading('ITM 360 | Feedback Robustness')
        print(samples['model'])
        print('Recorded experimental results (offline replay)\n')
        for i, case in enumerate(samples['cases'], 1):
            print(f"  {i}  {case['task_id']:<14} {case['title']}")
        print('  7  Final results (all 20 tasks)')
        print('  0  Exit')
        choice = input('\nChoose an option: ').strip()
        if choice == '0':
            return
        if choice == '7':
            show_summary(samples)
            pause('Return to menu', False)
        elif choice in {str(i) for i in range(1, len(samples['cases']) + 1)}:
            show_case(samples['cases'][int(choice) - 1])
        else:
            print('Please choose one of the listed options.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--no-pause', action='store_true', help='display without waiting for input')
    parser.add_argument('--example', help='HumanEval task number, e.g. 16 or HumanEval/16')
    args = parser.parse_args()
    # Some Windows terminals cannot encode every character in the original prompt.
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(errors='backslashreplace')
    path = Path(__file__).with_name('demo_samples.json')
    samples = json.loads(path.read_text(encoding='utf-8'))
    try:
        if args.example:
            task_id = args.example.split('/')[-1]
            case = next((c for c in samples['cases'] if c['task_id'].split('/')[-1] == task_id), None)
            if case is None:
                parser.error('unknown task; choose 16, 90, 6, 132, 95 or 162')
            show_case(case, args.no_pause)
        elif args.no_pause:
            for case in samples['cases']:
                show_case(case, True)
            show_summary(samples)
        else:
            menu(samples)
    except (EOFError, KeyboardInterrupt):
        print('\nDemo closed.')


if __name__ == '__main__':
    main()
