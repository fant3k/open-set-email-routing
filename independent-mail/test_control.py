import unittest
from collections import Counter
from urllib.error import HTTPError
from unittest.mock import Mock

from control import collect_month, select


def page(number, title):
    return f"""<title>debian-www Jan 2026 by subject</title>
    <center>Page {number} of 2 <a href="subject2.html">Next</a><hr></center>
    {title}<ul><li><a href="msg12345.html">Private Author</a>
    <em>author@example.org</em></li></ul>
    <hr><center>Footer</center>"""


class ControlTests(unittest.TestCase):
    def test_extracts_only_group_headings_across_pages(self):
        fetch = Mock()
        fetch.read.side_effect = [page(1, "Re: Keyboard &amp; focus"),
                                  page(2, "Mail editor@example.org")]
        data = collect_month(fetch, "debian-www", "2026/01")
        self.assertEqual(data, dict(status=200, pages=2, keys=["keyboard focus", "mail"]))
        self.assertEqual([c.args[0].rsplit("/", 1)[-1] for c in fetch.read.call_args_list],
                         ["subject.html", "subject2.html"])

    def test_missing_month_and_broken_index(self):
        fetch = Mock()
        fetch.read.side_effect = HTTPError("url", 404, "", {}, None)
        self.assertEqual(collect_month(fetch, "debian-www", "2026/01")["status"], 404)
        fetch.read.side_effect = None
        fetch.read.return_value = "<html>archive unavailable</html>"
        with self.assertRaises(ValueError):
            collect_month(fetch, "debian-www", "2026/01")

    def test_exclusion_precedence_and_counts(self):
        groups = {"": {"a": 1}, "w": {"a": 2}, "h": {"b": 1},
                  "cross": {"a": 1, "b": 2}, "keep": {"a": 3}}
        flow = {"a": Counter(), "b": Counter()}
        self.assertEqual(list(select(groups, {"w", "h"}, {"w"}, flow)), [("a", "keep")])
        self.assertEqual(flow["a"], Counter(headings=7, empty=1, w3c=2,
                         cross_list=1, repeats=2, retained=1))
        self.assertEqual(flow["b"], Counter(headings=3, history=1, cross_list=2))


if __name__ == "__main__":
    unittest.main()
