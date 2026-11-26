import unittest
import numpy as np
from routing import clean_subject, choose_cutoff, operating_point, split, keyword

class RoutingTests(unittest.TestCase):
    def test_replies_and_issue_numbers_collapse(self):
        self.assertEqual(clean_subject("Re: [CSSWG] Font layout #399"),clean_subject("Font Layout #352"))
    def test_time_order(self):
        rows=[{"year":y} for y in range(2012,2026)]
        a,b,c=split(rows,2019)
        self.assertLess(max(r["year"] for r in a),b[0]["year"])
        self.assertEqual([x["year"] for x in c],[2019])
    def test_threshold_uses_minimum_support(self):
        q=np.ones(49)
        self.assertGreater(choose_cutoff(q,q.astype(bool)),1)
        self.assertEqual(operating_point(q,q.astype(bool),1.01)["accepted"],0)
    def test_high_confidence_errors_trigger_review(self):
        q=np.full(100,.99)
        self.assertGreater(choose_cutoff(q,np.zeros(100,dtype=bool)),1)
        self.assertEqual(choose_cutoff(q,np.ones(100,dtype=bool)),.5)
    def test_keyword_ties_use_training_prior(self):
        self.assertEqual(keyword("layout unicode","public-webapps"),"public-webapps")

class ArchiveTests(unittest.TestCase):
    def test_earliest_ambiguous_topic_is_excluded_from_future_years(self):
        import hashlib
        import json
        from pathlib import Path
        import tempfile
        from unittest.mock import patch
        import routing
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            pages={
                "www-style/2019Jan":["[Tag] Same #1","Re: Same #2","Crossposted"],
                "public-webapps/2019JanMar":["Crossposted"],
                "www-style/2020Jan":["Re: Crossposted","Same","Fresh subject"],
            }
            manifest={}
            for key,subjects in pages.items():
                name,period=key.split("/")
                b=json.dumps(dict(list=name,period=period,subjects=subjects)).encode()
                path=root/"pages"/(key+".json")
                path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b)
                manifest[key]=dict(sha256=hashlib.sha256(b).hexdigest())
            (root/"manifest.json").write_text(json.dumps(dict(complete=True,verified=3,expected=3,pages=manifest)))
            with patch.object(routing,"ROOT",root):
                rows,stats=routing.load_topics(root)
                self.assertEqual([(r["text"],r["year"]) for r in rows],[("same",2019),("fresh subject",2020)])
                self.assertEqual(stats[2019]["ambiguous_headings"],2)
                self.assertEqual(stats[2020]["seen_earlier"],2)
                (root/"pages/www-style/2019Jan.json").write_text("{}")
                with self.assertRaisesRegex(ValueError,"checksum"):
                    routing.load_topics(root)

    def test_collector_retains_subjects_and_redacts_contacts(self):
        from collect import Subjects
        p=Subjects()
        p.feed('<main class="messages-list"><h2 class="heading">Re: draft at https://example.org/q</h2>'
               '<ul><li><a href="01.html">Author name</a></li></ul>'
               '<h2 class="heading">Contact foo@example.com</h2></main>');p.close()
        self.assertEqual(p.subjects,["Re: draft at [URL]","Contact [EMAIL]"])
