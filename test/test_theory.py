"""Theory claims (cosmobench.theory): one paper from its HTML to the rendered claims, without a model or the network."""
from __future__ import annotations

import random
import unittest
from unittest import mock

from cosmobench import theory as th


def m(latex: str) -> str:
    return f'<math alttext="{latex}" display="inline"><mi>x</mi></math>'


PAGE = f"""<html><body><article class="ltx_document"><h1>2609.00001v2</h1>
<p>We work in the synchronous gauge throughout this paper.
For a stiff fluid we find that the threshold of the collapse of the perturbation is {m("K_c = 0.552")} in all our runs.
We find that the expansion converges for the whole range of models only when {m("n > 2")} holds here.
The mass function obtained in the earlier simulations by Smith et al had the fitted slope {m("a = 1.75")} at late times.
We find that the ratio of the two amplitudes given in the abstract is {m("r = 0.31")} for every model.</p>
</article></body></html>"""
P = {"arxiv": "2609.00001", "title": "Collapse", "abstract": "The ratio is 0.31.", "published": "2026-09-01",
     "stratum": "A", "primary": "gr-qc", "domain": "gr-qc", "types": [], "surnames": ["Smithers"]}


class TestTheory(unittest.TestCase):
    def test_paper_to_claims(self):
        with mock.patch.object(th, "fetch_html", return_value=PAGE):
            p = {**P, "body": th.body(P)}
        self.assertTrue(th.eligible(p))
        self.assertEqual(p["body"]["version"], "v2")
        # left out: a trivial bound, a value cited from another work, a value of the abstract
        self.assertEqual([v["value"] for v in p["body"]["values"]], ["0.552"])
        draft = {"value": {"passage": 0, "template": "For a stiff fluid the collapse threshold is $K_c$ = {V}."},
                 "convention": {"convention": 0, "template": "The paper works in the {K}."}}
        claims = {c["type"]: c for c in th.render(p, {"draft": draft}, [], random.Random(0))}
        self.assertIn("0.552", claims["value"]["true_text"])
        self.assertGreater(abs(float(claims["value"]["value_pert"]) / 0.552 - 1), 0.2)
        self.assertEqual((claims["convention"]["value_true"], claims["convention"]["value_pert"]),
                         ("synchronous gauge", "Newtonian gauge"))
        purity = {"kind": "limit", "value": "98", "err": None, "context": r"a purity $>⟪98⟫\%$"}
        self.assertTrue(all(float(th.shift(purity, random.Random(n))) <= 100 for n in range(20)))
        draft["value"]["template"] = "For $w_0$ = 0.7 the collapse threshold is {V}."
        self.assertEqual(th.problem("value", draft["value"], p), "number that is not in the passage")


if __name__ == "__main__":
    unittest.main()
