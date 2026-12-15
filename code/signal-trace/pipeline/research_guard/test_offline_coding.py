import unittest
from pipeline.research_guard import offline_coding as grader


class Coding(unittest.TestCase):
    def test_allowed_programs(self):
        self.assertEqual(grader.first_unique_char(grader._INDEX,"aab"),2)
        self.assertEqual(grader.first_unique_char(grader._CHAR,"aab"),"b")
        self.assertEqual(grader.first_unique_char(grader._INDEX,"aabb"),-1)

    def test_other_programs_are_not_run(self):
        for extra in ("import os\n","x = ''.__class__\n","print(1)\n","@open\n"):
            with self.assertRaises(ValueError):
                grader.first_unique_char(extra+grader._INDEX,"aab")
        with self.assertRaises(ValueError):
            grader.recorded_palindrome("never graded")
