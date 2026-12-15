import unittest
import numpy as np
from pipeline.overlap.components import normalized_parts, project_components, project_along


class ComponentAccountingTests(unittest.TestCase):
    def test_parts_reconstruct_the_actual_direction_change_including_residual(self):
        rng=np.random.default_rng(12)
        x=rng.normal(size=(7,6));w=rng.normal(size=(4,6));gain=np.array([1.,2.,.5,1.5]);r=rng.normal(size=(7,4))
        eps=.01;z=x@w.T;b=z/np.sqrt(np.mean(z*z,axis=1)+eps)[:,None]*gain
        y=r+b;norms=np.stack([np.linalg.norm(r,axis=1),np.linalg.norm(y,axis=1)],axis=1)
        alpha,context=normalized_parts(x,w,gain,r,norms,eps)
        expected=y/norms[:,1,None]-r/norms[:,0,None]
        np.testing.assert_allclose(alpha@(w*gain[:,None]).T+context,expected,atol=1e-14)

    def test_group_difference_decomposes_without_pairing_questions(self):
        rng=np.random.default_rng(4)
        basis=rng.normal(size=(4,6));a=rng.normal(size=(5,6));res=rng.normal(size=(5,4))
        d=a@basis.T+res
        values=project_components(a,basis,res,d)
        np.testing.assert_allclose(values['unit_share'].sum(axis=1)+values['context_share'],1.,atol=1e-14)
        self.assertTrue(np.all(values['reconstruction_relative']<1e-14))

    def test_common_axis_accounts_for_measured_mean_not_synthetic_gap(self):
        basis=np.array([[1.,0.],[0.,1.]])
        alpha=np.array([[2.,3.]])
        context=np.array([[1.,-1.]])
        actual=alpha@basis.T+context
        gap=np.array([[.1,.2]])
        values=project_along(alpha,basis,context,actual,gap)
        np.testing.assert_allclose(values['unit_share'], [[2/7,6/7]])
        np.testing.assert_allclose(values['context_share'], [-1/7])
        np.testing.assert_allclose(values['unit_share'].sum(axis=1)+values['context_share'],1.)
        zero=project_along(alpha,basis,context,actual,np.zeros_like(gap))
        self.assertTrue(np.isnan(zero['unit_share']).all())


if __name__=='__main__':unittest.main()
