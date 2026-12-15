"""The six switches select actual maps, not entire layers or modified inputs."""
import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from replay5 import design,choice,O,F,names,key,PACKS

class Slices(unittest.TestCase):
    def test_complete_and_disjoint(self):
        masks=design()
        def chosen(label):
            return {key(i,t) for i in range(35) for t in (O,F)
                    if choice(label,i,t)=='best'}
        self.assertEqual(chosen('0'),set())
        self.assertEqual(chosen('63'),set(names()))
        single=[chosen(str(2**i)) for i in range(6)]
        self.assertEqual(list(map(len,single)),[19,20,7,7,8,8])
        self.assertEqual(len(set.union(*single)),69)
        for m in range(64):
            self.assertIn(str(m),masks)
            self.assertEqual(chosen(str(m)),set().union(*(s for i,s in enumerate(single) if m&(1<<i))))
        self.assertEqual(len(masks),71)
        for label in masks:
            self.assertEqual(choice(label,0,O),'stock')
            self.assertTrue(all(choice(label,i,t) in PACKS for i in range(35) for t in (O,F)))
        for i in range(35):
            self.assertEqual(choice('current',i,F),'current')
            self.assertEqual(choice('current',i,O),'current' if i else 'stock')

    def test_isolation_and_restoration(self):
        for tag,sites in [('21',[21]),('24',[24]),('both',[21,24])]:
            for k in names():
                _,i,t,_=k.split('.')
                flip=int(i) in sites and t==O
                self.assertEqual(choice('add'+tag,int(i),t),'best' if flip else 'stock')
                self.assertEqual(choice('drop'+tag,int(i),t),'stock' if flip else 'best')
if __name__=='__main__':unittest.main()
