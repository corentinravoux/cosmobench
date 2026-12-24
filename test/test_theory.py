"""Theory claims (cosmobench.theory): one paper from its HTML to the rendered claims, without a model or the network."""
from __future__ import annotations

import random
import unittest
from unittest import mock

from cosmobench import theory as th

EQ = r"\ddot{\phi} = -3H\dot{\phi} - V^{\prime}(\phi) + \frac{1}{2}\beta\dot{\phi}^{2}"
PAGE = f"""<html><body><article><h1>2609.00001v2</h1>
<p>We work in the synchronous gauge throughout this paper. The field obeys</p>
<table class="ltx_equation"><tr><td><math alttext="{EQ}" display="block"><mi>x</mi></math></td>
<td><span class="ltx_tag ltx_tag_equation">(7)</span></td></tr></table>
<p>where the coupling is constant.</p></article></body></html>"""
P = {"arxiv": "2609.00001", "title": "A coupled scalar", "abstract": "We study a coupled scalar field.", "published": "2026-09-01",
     "stratum": "A", "primary": "gr-qc", "domain": "gr-qc", "types": [], "surnames": ["Smithers"]}


class TestTheory(unittest.TestCase):
    def test_paper_to_claims(self):
        with mock.patch.object(th, "fetch_html", return_value=PAGE):
            p = {**P, "body": th.body(P)}
        self.assertTrue(th.eligible(p))
        self.assertEqual(p["body"]["version"], "v2")
        e = p["body"]["equations"][0]
        self.assertEqual(e["tag"].strip("()"), "7")
        whats = [a["what"] for a in e["alterations"]]
        self.assertIn("sign of term 2", whats)
        self.assertNotIn("sign of term 1", whats)            # no overall sign
        keep = whats.index("sign of term 3")
        struck = [j for j in range(len(whats)) if j != keep]
        draft = {"equation": {"equation": 0, "template": "The scalar obeys {E}.", "unsafe": struck[:1], "guessable": struck[1:]},
                 "convention": {"convention": 0, "template": "The paper works in the {K}."}}
        claims = {c["type"]: c for c in th.render(p, {"draft": draft}, [], random.Random(0))}
        self.assertEqual(claims["equation"]["kind"], "sign of term 3")
        self.assertIn("+ \\frac{1}{2}", claims["equation"]["true_text"])
        self.assertIn("- \\frac{1}{2}", claims["equation"]["pert_text"])
        self.assertEqual((claims["convention"]["value_true"], claims["convention"]["value_pert"]),
                         ("synchronous gauge", "Newtonian gauge"))
        draft["equation"]["unsafe"] = [*struck, keep]
        self.assertIn("unsafe or guessable", th.problem("equation", draft["equation"], p))

    def test_equations_left_out(self):
        for latex in (r"a = b", r"x \simeq a + b", r"x = 2ab + 3ab"):   # one term, no equality, terms equal but for the number
            self.assertEqual(th.alterations(latex, set()), [], latex)


if __name__ == "__main__":
    unittest.main()
