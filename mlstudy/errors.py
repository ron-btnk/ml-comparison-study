"""One error type for problems the user can fix.

run.py catches StudyError and prints the problem plus the fix, instead of a
long Python traceback. Real bugs still show a traceback, which is what we want.
"""


class StudyError(Exception):
    def __init__(self, problem: str, fix: str):
        super().__init__(problem)
        self.problem = problem
        self.fix = fix

    def __str__(self) -> str:
        return f"{self.problem}\n  How to fix: {self.fix}"
