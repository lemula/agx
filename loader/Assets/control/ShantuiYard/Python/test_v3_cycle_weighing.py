import unittest

from v3_cycle_weighing import evaluate, fitted


def trial(x, y, material='rock'):
    return dict(spec=dict(medium=material),physical=dict(estimate_kg=x,payload_kg=x+50,
                                                        minimum_bucket_kg=y))


class WeighingTests(unittest.TestCase):
    def test_conjunctive_diagnostic_and_missingness(self):
        rows=[trial(500,560),trial(600,660),trial(800,860)]
        fit=fitted(rows)
        self.assertAlmostEqual(fit['fits']['screen']['intercept'],50.)
        result=evaluate([trial(570,602,'wet'),trial(660,590,'wet'),
                         trial(880,None),trial(900,930)],fit)
        self.assertEqual(result['measured'],3)
        self.assertEqual(result['above_range'],1)
        raw=result['screen']['raw']
        self.assertEqual(raw['above_only'],1)
        self.assertEqual(raw['below_only'],1)
        self.assertEqual(raw['reference_below'],1)
        self.assertEqual(result['screen']['affine']['below_only'],0)
        self.assertNotIn('screen',evaluate([trial(520,None)],fit))

    def test_no_unknowns_in_fit_or_invented_slope(self):
        with self.assertRaises(ValueError):
            fitted([trial(700,800)]*4)
        with self.assertRaises(ValueError):
            fitted([trial(600,670),trial(700,800),trial(760,850,'lime')])
        with self.assertRaises(ValueError):
            fitted([trial(600,670),trial(700,800),trial(760,float('nan'))])


if __name__=='__main__':
    unittest.main()
