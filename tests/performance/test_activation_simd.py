"""CPU-only rational oracle/reader counterexamples; synthetic is not GPU proof."""
from fractions import Fraction as F
import copy
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
from verify_activation_simd import (ReviewError, KINDS, GUARD, binary_round, power2,
    round_even, f32_value, f32_divide, f32_multiply, f32_half, quantize_block,
    quantize, fixture_cases, write_fixtures, read_owned, review_capture, terminal_contract, uint)


class RationalPrimitiveTest(unittest.TestCase):
    def test_integer_even_ties_both_signs(self):
        for a,b in ((1,0),(3,2),(5,2),(7,4)):
            self.assertEqual(round_even(F(a,2)),b)
            self.assertEqual(round_even(-F(a,2)),-b)

    def test_f32_normal_midpoint_and_carry(self):
        self.assertEqual(binary_round(1+power2(-24),8,23),0x3f800000)
        self.assertEqual(binary_round(1+3*power2(-24),8,23),0x3f800002)
        self.assertEqual(binary_round(2-power2(-24),8,23),0x40000000)
        self.assertEqual(binary_round((2-power2(-24))*power2(127),8,23),0x7f800000)

    def test_f32_subnormal_midpoints_and_signed_zero(self):
        self.assertEqual(binary_round(power2(-150),8,23),0)
        self.assertEqual(binary_round(3*power2(-150),8,23),2)
        self.assertEqual(binary_round(-power2(-151),8,23),0x80000000)
        self.assertEqual(f32_multiply(0x80000000,0xbf800000),0)
        self.assertEqual(f32_divide(0,0xbf800000),0x80000000)

    def test_f16_rounding_boundaries(self):
        vectors=[(power2(-25),0),(3*power2(-25),2),
                 (power2(-14)-power2(-25),0x400),
                 (1+power2(-11),0x3c00),(1+3*power2(-11),0x3c02),
                 (F(65504),0x7bff),(F(65520),0x7c00)]
        for value,wanted in vectors:
            self.assertEqual(binary_round(value,5,10),wanted)
            self.assertEqual(binary_round(-value,5,10),wanted|0x8000)
        self.assertEqual(f32_half(0x80000000),0x8000)

    def test_f32_finite_word_round_trip(self):
        for e in range(255):
            for fraction in (0,1,0x3fffff,0x7ffffe,0x7fffff):
                for sign in (0,0x80000000):
                    bits=(e<<23)|fraction|sign
                    self.assertEqual(binary_round(f32_value(bits),8,23,bool(sign)),bits)

    def test_each_divide_multiply_rounds(self):
        self.assertEqual(f32_divide(0x3f800000,0x42fe0000),0x3c010204)
        self.assertEqual(f32_divide(0x3f800000,0x3c010204),0x42fe0000)
        self.assertEqual(f32_half(0x3c010204),0x2008)
        self.assertEqual(f32_divide(1,0x42fe0000),0)
        self.assertEqual(f32_divide(0x3f800000,1),0x7f800000)

    def test_reject_non_integer_raw(self):
        for bad in (True,-1,1<<32,1.0):
            with self.assertRaises(ReviewError):uint(bad)


class QuantizationTest(unittest.TestCase):
    def test_zero_signed_zero_all_bytes(self):
        for kind,(width,size) in KINDS.items():
            for word in (0,0x80000000):
                self.assertEqual(quantize([word]*width,kind,0x100),(bytes(size),0x100))

    def test_q8_0_full_layout_and_nearest_even_codes(self):
        vals=[F(127),F(1,2),F(3,2),F(5,2),F(7,2),F(-1,2),F(-3,2),F(-5,2)]
        words=[binary_round(x,8,23) for x in vals]+[0]*24
        expected=struct.pack('<H32b',0x3c00,127,0,2,2,4,0,-2,-2,*([0]*24))
        self.assertEqual(quantize(words,'q8_0'),(expected,0))

    def test_q8_k_full_codes_and_signed_group_sums(self):
        words=[0xc2fe0000]+[0x3f800000]*255
        codes=[-127]+[1]*255
        expected=struct.pack('<I256b16h',0x3f800000,*codes,-112,*([16]*15))
        self.assertEqual(quantize(words,'q8_k'),(expected,0))

    def test_first_absmax_sign_is_leftmost(self):
        for a,b in ((0,31),(31,32),(63,64),(127,128),(0,255)):
            words=[0]*256;words[a]=0x42fe0000;words[b]=0xc2fe0000
            positive,flags=quantize(words,'q8_k');self.assertEqual(flags,0)
            words[a],words[b]=words[b],words[a]
            negative,flags=quantize(words,'q8_k');self.assertEqual(flags,0)
            self.assertEqual(positive[:4],struct.pack('<I',0xbf800000))
            self.assertEqual(negative[:4],struct.pack('<I',0x3f800000))
            # selected value always maps to -127; opposite tie maps to +127.
            self.assertEqual(positive[4+a],129);self.assertEqual(positive[4+b],127)

    def test_q8_0_does_not_retain_maximum_sign(self):
        a=[0x42fe0000,0xc2fe0000]+[0]*30
        b=a.copy();b[:2]=list(reversed(b[:2]))
        self.assertEqual(quantize(a,'q8_0')[0][:2],quantize(b,'q8_0')[0][:2])

    def test_scale_underflow_zero_vs_inverse_overflow(self):
        for word in (1,2,63):
            self.assertEqual(quantize([word]*32,'q8_0'),(bytes(34),0))
        self.assertEqual(quantize([64]*32,'q8_0'),(bytes(34),2))
        self.assertEqual(quantize([0x7f7fffff]*32,'q8_0'),(bytes(34),2))
        self.assertEqual(quantize([1]*256,'q8_k'),(bytes(292),2))

    def test_all_nan_classes_inf_reject_block_only_preserve_status(self):
        for kind,(width,size) in KINDS.items():
            good=[0x3f800000]*width
            expected,_=quantize(good,kind)
            for bad in (0x7f800000,0xff800000,0x7f800001,0xff800001,0x7fc00001,0xffc00001):
                for lane in (0,width-1):
                    invalid=good.copy();invalid[lane]=bad
                    out,status=quantize(good+invalid+good,kind,0x100)
                    self.assertEqual(out,expected+bytes(size)+expected)
                    self.assertEqual(status,0x102)
            self.assertEqual(quantize(good,kind,0x102)[1],0x102)

    def test_whole_shape_required(self):
        for words in ([],[0]*31,[0]*33):
            with self.assertRaises(ReviewError):quantize(words,'q8_0')


class FixtureAndReaderTest(unittest.TestCase):
    def tiny_capture(self,root):
        fixture=root/'fixtures';fixture.mkdir();capture=root/'capture';capture.mkdir()
        case={'name':'one','kind':'q8_k','blocks':1,'input_file':'one.u32','initial_status':0x100}
        raw=struct.pack('<256I',0xc2fe0000,*([0x3f800000]*255))
        (fixture/'one.u32').write_bytes(raw)
        (fixture/'manifest.json').write_text(json.dumps({'schema':'activation-simd-fixtures-v1','cases':[case]}))
        out,status=quantize(struct.unpack('<256I',raw),'q8_k',0x100)
        target=capture/'one';target.mkdir()
        (target/'input-final.bin').write_bytes(GUARD+raw+GUARD)
        for phase in ('scalar','simd'):
            (target/f'{phase}-output.bin').write_bytes(GUARD+out+GUARD)
            (target/f'{phase}-status.bin').write_bytes(GUARD+struct.pack('<I',status)+GUARD)
        (capture/'manifest.json').write_text(json.dumps({'schema':'activation-simd-capture-v1',
            'complete':True,'cases':1,'performance_acceptance':False}))
        terminal={'schema':'activation-simd-terminal-v1','commands':[
            {'mode':phase,'status':4,'error':None,'retained':True,'commit_calls':1,'wait_calls':1,
             'groups':[1,1,1],'threads':[64,1,1],
             'function_name':'engine_activation_q8_'+('ieee' if phase=='scalar' else 'simd32_ieee')+'_msl400_v1'}
            for phase in ('scalar','simd')]}
        (target/'terminal.json').write_text(json.dumps(terminal))
        return fixture,capture,target

    def test_fixture_coverage_and_bounded_total(self):
        counts={kind:set() for kind in KINDS};masks=set();names=set();total=0
        for case,words in fixture_cases():
            self.assertNotIn(case['name'],names);names.add(case['name'])
            counts[case['kind']].add(case['blocks']);masks.add(case['initial_status'])
            total+=len(words)*4
        self.assertEqual(masks,{0,0x100})
        for values in counts.values():self.assertTrue({1,2,3,63,64,65,128,255}<=values)
        self.assertTrue(1_000_000 <= total <= 10_000_000)

    def test_fixture_write_and_refuse_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'new';manifest=write_fixtures(path)
            suite=json.loads(manifest.read_text())
            self.assertEqual(suite['schema'],'activation-simd-fixtures-v1')
            self.assertGreater(len(suite['cases']),100)
            with self.assertRaises(FileExistsError):write_fixtures(path)

    def test_full_capture_then_each_resource_corruption(self):
        with tempfile.TemporaryDirectory() as temp:
            f,c,target=self.tiny_capture(Path(temp))
            self.assertTrue(review_capture(f,c)['mathematics_pass'])
            for leaf in ('input-final.bin','scalar-output.bin','simd-output.bin','scalar-status.bin','simd-status.bin'):
                path=target/leaf;original=path.read_bytes()
                for offset in (0,64,len(original)-1):
                    data=bytearray(original);data[offset]^=1;path.write_bytes(data)
                    with self.assertRaises(ReviewError):review_capture(f,c)
                    path.write_bytes(original)

    def test_terminal_error_cannot_pass_equal_arrays(self):
        with tempfile.TemporaryDirectory() as temp:
            f,c,target=self.tiny_capture(Path(temp));path=target/'terminal.json'
            terminal=json.loads(path.read_text());terminal['commands'][1].update(status=5,error={'code':2})
            path.write_text(json.dumps(terminal))
            with self.assertRaises(ReviewError):review_capture(f,c)

    def test_terminal_geometry_names_counts_and_retention(self):
        with tempfile.TemporaryDirectory() as temp:
            f,c,target=self.tiny_capture(Path(temp))
            terminal=json.loads((target/'terminal.json').read_text())
            self.assertTrue(terminal_contract(terminal,1))
            for phase,key,value in ((0,'mode','simd'),(1,'function_name','wrong'),
                                    (0,'groups',[2,1,1]),(1,'threads',[32,1,1]),
                                    (0,'commit_calls',2),(1,'wait_calls',True),
                                    (0,'retained',False)):
                broken=copy.deepcopy(terminal);broken['commands'][phase][key]=value
                with self.subTest(key=key,value=value):
                    with self.assertRaises(ReviewError):terminal_contract(broken,1)
            with self.assertRaises(ReviewError):terminal_contract(terminal,65)

    def test_capture_incomplete_or_wrong_count_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            f,c,target=self.tiny_capture(Path(temp));path=c/'manifest.json'
            original=json.loads(path.read_text())
            for key,value in (('complete',False),('cases',2),('cases',True),('performance_acceptance',True)):
                broken=dict(original);broken[key]=value;path.write_text(json.dumps(broken))
                with self.subTest(key=key,value=value):
                    with self.assertRaises(ReviewError):review_capture(f,c)

    def test_hardlink_and_symlink_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'raw';path.write_bytes(b'raw');alias=Path(temp)/'alias'
            os.link(path,alias)
            with self.assertRaises(ReviewError):read_owned(path,{})
            alias.unlink();alias.symlink_to(path)
            with self.assertRaises(ReviewError):read_owned(alias,{})

    def test_read_and_close_failure_preserves_primary(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'raw';path.write_bytes(b'raw');real_open=Path.open
            class FaultFile:
                def __init__(self,file):self.file=file
                def fileno(self):return self.file.fileno()
                def read(self,*a):raise OSError('first-read-error')
                def close(self):self.file.close();raise OSError('second-close-error')
            with patch.object(Path,'open',lambda p,*a,**kw:FaultFile(real_open(p,*a,**kw))):
                with self.assertRaisesRegex(OSError,'first-read-error') as caught:read_owned(path,{})
            self.assertTrue(any('second-close-error' in n for n in caught.exception.__notes__))

    def test_close_failure_prevents_identity_publication(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'raw';path.write_bytes(b'raw');real_open=Path.open;identities={}
            class FaultFile:
                def __init__(self,file):self.file=file
                def fileno(self):return self.file.fileno()
                def read(self,*a):return self.file.read(*a)
                def close(self):self.file.close();raise OSError('close-error')
            with patch.object(Path,'open',lambda p,*a,**kw:FaultFile(real_open(p,*a,**kw))):
                with self.assertRaisesRegex(OSError,'close-error'):read_owned(path,identities)
            self.assertEqual(identities,{})


if __name__=='__main__':
    unittest.main()
