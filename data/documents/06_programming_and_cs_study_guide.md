# Programming and Computer Science Study Guide

CS and programming require hands-on coding, tracing logic, and testing edge cases.

## Practice by Writing Code
You learn programming by writing and running code, not by reading it. For every new idea in a lecture, type a small example yourself, run it, then change it and predict what will happen before you run it again. Rewrite lecture examples from memory a day later as a self-test.

## Know What the Code Should Do
Before you write or fix code, decide what the correct output is. Write a few test cases with known inputs and expected outputs. For complex tasks, start with a simplified case whose answer you can work out by hand, or compare against output you trust.

## Trace & Test Edge Cases
Trace small inputs by hand and test empty inputs, boundary values, and bad inputs.

A tracing table helps: one column per variable and one row per step, so you can see how each value changes as the program runs.

## Read Error Messages
Python reports two kinds of errors:
- A syntax error means the code could not be parsed. Python shows the line and points to where it noticed the problem, but the real mistake can be just before that spot, for example a missing colon or bracket.
- An exception happens while the program runs, even when the syntax is correct.

When an exception occurs, Python prints a traceback. Read it from the bottom up: the last line names the error type (such as ZeroDivisionError, NameError or TypeError) and gives details, and the lines above it show the file and line number of each call that led there. When you handle errors with try/except, catch the specific error you expect instead of hiding every error.

## Debug Step by Step
Reproduce bugs on a small case, read error messages closely, and change one thing at a time.

A systematic process:
1. Make it fail every time. A bug that appears only sometimes is very hard to fix; first find an input that always triggers it.
2. Make it fail fast. Shrink the input and narrow down where the problem is, for example by checking values halfway through the code (divide and conquer).
3. Check you are running what you think: the right file, the right data and the right version.
4. Change one thing at a time, for a reason, and rerun all your tests after each change, because a fix can create a new bug.
5. Keep notes of what you tried so you do not repeat experiments and can explain the problem clearly.
6. Fix the cause, not only the symptom, and keep the failing case as a test so the bug does not come back.

## Ask for Help Early
If you have been stuck on a bug for around ten minutes, explain the problem out loud to a classmate, a teaching assistant, or even a rubber duck. When the same mistake keeps happening, add a check or assertion that catches it automatically.

## Weekly Practice Routine
Two or three short coding sessions per week beat one long session. In each, solve one problem from memory and one new exercise.
