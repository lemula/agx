from pathlib import Path
import unittest

from v3_cycle_design import allocation
from v3_cycle_patches import paired, verify, REFERENCE
from v3_cycle_run import HELD_OUT


class SurroundingHeap(unittest.TestCase):
    def test_reference_always_uses_original_station_material(self):
        design = allocation()
        visited = set()
        for name in ('S','R'):
            for medium in HELD_OUT:
                samples, site, control, other = paired(design, Path('unused'), 'frozen', name, medium)
                self.assertEqual((site,control,other), REFERENCE[name])
                self.assertNotEqual(other, control)
                self.assertEqual(len(samples), 4)
                for a,b in samples.values():
                    x,y = [design['planned'][k.name] for k in (a,b)]
                    self.assertEqual(x['program'], name)
                    self.assertEqual(y, dict(x, medium=medium))
                    self.assertEqual(x['medium'], control)
                    self.assertEqual('S02' if name=='S' else 'S01',site)
                    visited.add(b.name)
        self.assertEqual(visited,set(design['groups']['unseen']))

    def test_changed_unvisited_heap_invalidates_analysis(self):
        cells = {k:dict(geometry=dict(other_media=['sand','sand'])) for k in 'abcd'}
        result = dict(pairs=cells, templates=4, media=['rock','wet'])
        verify(result,'sand','rock','wet')
        cells['a']['geometry']['other_media'][0] = 'rock'
        with self.assertRaises(ValueError):
            verify(result,'sand','rock','wet')
        with self.assertRaises(ValueError):
            paired(allocation(),Path('unused'),'frozen','S','rock')


if __name__=='__main__':
    unittest.main()
