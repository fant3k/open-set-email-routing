from collections import Counter, defaultdict
import unittest
from unittest.mock import patch

import numpy as np
from archive import EmptyMonth, Fetcher, MonthlyFetcher
from evaluate import (KNOWN, NAMES, P, SPLITS, calibrate, choose_cutoff, cluster_intervals,
                      family, select, summarize)


class MixedTests(unittest.TestCase):
    def test_near_repeat_crosspost_and_historical_exclusions_precede_cap(self):
        groups = {s:defaultdict(lambda:defaultdict(Counter)) for s in SPLITS}
        flow = {s:{n:Counter() for n in NAMES} for s in SPLITS}
        def add(s,n,t):
            groups[s][family(t)][n][t] += 1
            flow[s][n]["indexed"] += 1
        a,b = KNOWN[:2]
        u = P["unseen"][0]
        add("train",a,"issue with boot image v7")
        add("train",a,"boot image issue with v8")
        add("train",u,"old unknown")
        for i in range(1002):
            add("train",a,f"token{i}")
            add("test",a,f"token{i}")
        add("validation",a,"image boot issue with v9")
        add("test",a,"old unknown")
        add("test",a,"shared subject")
        add("test",u,"shared subject")
        add("test",b,"fresh")
        rows = select(groups,flow)
        self.assertEqual(len(rows["train"]),1000)
        self.assertFalse(rows["validation"])
        self.assertEqual(rows["test"],[dict(text="fresh",label=b)])
        self.assertEqual(flow["train"][a]["near_repeat"],1)
        self.assertEqual(flow["test"][a]["historical"],1003)

    def test_calibration_matches_frozen_recipe_and_handles_abstention(self):
        self.assertEqual(choose_cutoff(np.full(60,.67),np.ones(60,bool)),.5)
        self.assertEqual(choose_cutoff(np.full(49,.9),np.ones(49,bool)),1.01)
        conf = np.linspace(.50,.99,50)
        sim = np.arange(50)/50
        cut,matched = calibrate(conf,sim,.6)
        self.assertEqual(cut,np.quantile(sim[conf>=.6],.1,method="lower"))
        self.assertEqual(sum(conf>=matched),sum((conf>=.6)&(sim>=cut)))
        self.assertEqual(calibrate(conf,sim,1.01),(None,1.01))

    def test_mixed_denominators_and_undefined_risk(self):
        a,b = KNOWN[:2]
        u = P["unseen"][0]
        y = np.array([a,a,b,u,u])
        pred = np.array([a,b,b,a,b])
        mask = np.array([1,1,0,1,0],bool)
        out = summarize(y,pred,mask)
        self.assertEqual(out["mixed"]["risk"],2/3)
        self.assertEqual(out["known"]["risk"],.5)
        self.assertEqual(out["unseen"]["coverage"],.5)
        self.assertFalse(out["meets_all"])
        none = summarize(y,pred,np.zeros(len(y),bool))
        self.assertIsNone(none["mixed"]["risk"])
        self.assertIsNone(cluster_intervals(none["by_list"])["known"]["risk"]["ci"])

    def test_confirmed_empty_index(self):
        f = MonthlyFetcher("debian-security","2022/10")
        html = "<title>debian-security Oct 2022 by subject</title>There are 0 messages. Page 1 of 1"
        with patch.object(Fetcher,"read",return_value=html):
            with self.assertRaises(EmptyMonth):
                f.read(f.first)


if __name__ == "__main__":
    unittest.main()
