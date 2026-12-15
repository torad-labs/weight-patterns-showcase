"""Known native layouts and explicit lineage, independent of experiment outputs."""
import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pipeline.native_records.native_trace import checkpoint_values, linked_inputs, snapshot_values


class NativeTraceTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='a-native-trace-',dir='/tmp')
        self.path=Path(self.tmp.name)/'data.bin'

    def tearDown(self):
        self.tmp.cleanup()

    def store(self,raw,kind,shape,strides):
        # Splits cross element boundaries, as content chunks need not align to
        # an element. Logical tensor reading must respect original strides.
        self.path.write_bytes(raw)
        chunks=[]
        for start in range(0,len(raw),3):
            part=raw[start:start+3]
            chunks.append({'offset':start,'bytes':len(part),'sha256':hashlib.sha256(part).hexdigest()})
        return {'bytes':len(raw),'type':kind,'shape':shape,'strides':strides,'chunks':chunks}

    def test_padded_native_rows_keep_values_not_padding(self):
        s=self.store(np.array([1,-2,999,3,4],dtype='<f4').tobytes(),'f32',[2,2,1,1],[4,12,24,24])
        np.testing.assert_array_equal(snapshot_values(self.path,s),[1,-2,3,4])

    def test_prefill_with_no_requested_scores_has_an_empty_output(self):
        s=self.store(b'','f32',[262144,0,1,1],[4,1048576,0,0])
        values=snapshot_values(self.path,s)
        self.assertEqual(values.dtype,np.dtype('<f4'))
        self.assertEqual(values.size,0)

    def test_bf16_is_decoded_as_bf16_not_half_or_integer(self):
        raw=np.array([0x3f80,0xc000,0x3f00],dtype='<u2').tobytes()
        self.path.write_bytes(b'header'+raw)
        w={'native_type':'bf16','offset_bytes':6,'bytes':6,'shape':[3,1,1,1]}
        np.testing.assert_array_equal(checkpoint_values(self.path,w),[1,-2,0.5])

    def test_changed_chunk_is_not_silently_read(self):
        s=self.store(np.array([1],dtype='<f4').tobytes(),'f32',[1,1,1,1],[4,4,4,4])
        self.path.write_bytes(b'bad!')
        with self.assertRaisesRegex(ValueError,'chunk'):
            snapshot_values(self.path,s)

    def test_unknown_quantizer_is_not_treated_as_f16(self):
        self.path.write_bytes(b'\x00'*18)
        with self.assertRaisesRegex(ValueError,'native type'):
            checkpoint_values(self.path,{'native_type':'q4_0','bytes':18,'offset_bytes':0,'shape':[32,1,1,1]})

    def test_equal_names_do_not_create_a_producer(self):
        event={'inputs':[{'layout':{'name':'norm-0'},'producer_event':None,
                          'source_status':'backend copy; unresolved'},
                         {'layout':{'name':'norm-0'},'producer_event':42},
                         {'layout':{'name':'cache'},'cache_state':17},
                         {'layout':{'name':'W'},'weight':{'name':'blk.0.attn_q.weight'}},None]}
        links=linked_inputs(event)
        self.assertEqual([(x['port'],x['kind'],x.get('event')) for x in links],
                         [(0,'unresolved',None),(1,'producer',42),(2,'cache',17),(3,'weight',None)])


if __name__=='__main__':
    unittest.main()
