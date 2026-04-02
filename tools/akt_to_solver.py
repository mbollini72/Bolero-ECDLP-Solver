#!/usr/bin/env python3
"""
akt_to_solver.py — AKT Log to Solver Parameter Converter

Parses Armadillo Key Tool (AKT) log files and converts certificate data
into solver-ready parameters (polynomial basis hex coordinates).

Pipeline:
  1. Parse BaseP, Pub.X, Pub.Y from AKT log (decimal, ONB2 representation)
  2. Compute base point G from BaseP seed (via basepointinit algorithm)
  3. Convert Pub.X/Pub.Y from ONB2 to polynomial basis
  4. Verify all points are on the curve
  5. Output solver-ready parameters

Usage:
    python akt_to_solver.py <akt_log_file>
    python akt_to_solver.py <akt_log_file> --server-cmd    # output server launch command
    python akt_to_solver.py <akt_log_file> --json           # output as JSON
    python akt_to_solver.py --test                           # run self-test with known values

Requires basepointinit.py in the same directory.
"""

import sys
import os
import re
import json
import argparse

# Import from basepointinit.py (same directory)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from basepointinit import (
    build_conversion_matrices, basepointinit, onb2_to_poly,
    check_on_curve, MASK113,
    gf2_mul, gf2_sqr, gf2_inv, gf2_add, gf2_reduce,
    ec_add as bp_ec_add, ec_mul as bp_ec_mul
)
import random


def parse_akt_log(filepath):
    """Parse an AKT log file (.akt INI or text log) and extract certificate data.

    Supports TWO formats:
      1. AKT INI format (.akt files from Armadillo Key Tool):
         [Certificate0]
         chk=4C21D9C7
         pub=BaseP,PubX_ONB2,PubY_ONB2

      2. AKT text log format (output from AKT GUI):
         Chk : 4C21D9C7
         BaseP : 3649838548
         Pub.X : 8660193695681404012753461596398848
         Pub.Y : 5438096443774117516227186195288976
    """
    with open(filepath, 'r') as f:
        content = f.read()

    certs = []
    meta = {}

    # ── Try INI format first (.akt files) ──
    cert_sections = re.findall(r'\[Certificate(\d+)\](.*?)(?=\[Certificate|\Z)',
                                content, re.DOTALL)
    if cert_sections:
        for idx_str, section in cert_sections:
            chk_m = re.search(r'chk\s*=\s*([0-9A-Fa-f]+)', section)
            pub_m = re.search(r'pub\s*=\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)', section)
            salt_m = re.search(r'salt\s*=\s*([0-9A-Fa-f]+)', section)
            level_m = re.search(r'level\s*=\s*(\d+)', section)
            flag_m = re.search(r'first_dw\s*=\s*([0-9A-Fa-f]+)', section)

            if pub_m:
                cert = {
                    'index': int(idx_str),
                    'chk': chk_m.group(1) if chk_m else None,
                    'basep': int(pub_m.group(1)),
                    'pubx_dec': int(pub_m.group(2)),
                    'puby_dec': int(pub_m.group(3)),
                    'salt': salt_m.group(1) if salt_m else None,
                    'level': int(level_m.group(1)) if level_m else None,
                    'flag': f'0x{flag_m.group(1)}' if flag_m else None,
                }
                certs.append(cert)
        if certs:
            meta['format'] = 'akt_ini'
            # Extract filename as project hint
            meta['source_file'] = os.path.basename(filepath)
            return certs, meta

    # ── Fallback: text log format ──
    chk_pattern = re.compile(r'Chk\s*:\s*([0-9A-Fa-f]+)')
    basep_pattern = re.compile(r'BaseP\s*:\s*(\d+)')
    pubx_pattern = re.compile(r'Pub\.X\s*:\s*(\d+)')
    puby_pattern = re.compile(r'Pub\.Y\s*:\s*(\d+)')

    chk_matches = list(chk_pattern.finditer(content))
    basep_matches = list(basep_pattern.finditer(content))
    pubx_matches = list(pubx_pattern.finditer(content))
    puby_matches = list(puby_pattern.finditer(content))

    if len(basep_matches) != len(pubx_matches) or len(basep_matches) != len(puby_matches):
        print(f"  WARNING: Mismatched counts: {len(basep_matches)} BaseP, "
              f"{len(pubx_matches)} Pub.X, {len(puby_matches)} Pub.Y")

    for i in range(min(len(basep_matches), len(pubx_matches), len(puby_matches))):
        chk_hex = chk_matches[i].group(1) if i < len(chk_matches) else None
        certs.append({
            'index': i,
            'chk': chk_hex,
            'basep': int(basep_matches[i].group(1)),
            'pubx_dec': int(pubx_matches[i].group(1)),
            'puby_dec': int(puby_matches[i].group(1)),
        })

    project_id = re.search(r'Project ID\s*:\s*(.+)', content)
    timestamp = re.search(r'TimeStamp\s*:\s*(\S+)', content)

    if project_id:
        meta['project_id'] = project_id.group(1).strip()
    if timestamp:
        meta['timestamp'] = timestamp.group(1).strip()
    meta['format'] = 'text_log'

    return certs, meta


def convert_certificate(cert, M_fwd, M_inv=None, verbose=False):
    """Convert a single certificate from AKT format to solver parameters."""
    basep = cert['basep']
    pubx_dec = cert['pubx_dec']
    puby_dec = cert['puby_dec']

    # Step 1: Compute base point G from BaseP seed
    # CRITICAL: pass M_inv (poly→ONB2) for root swap detection!
    # Without it, basepointinit may select the wrong y-coordinate.
    result = basepointinit(basep, M_fwd, M_poly_to_onb2=M_inv, verbose=verbose)
    if result is None:
        return None

    gx, gy = result

    # Step 2: Convert Pub.X/Y from ONB2 to polynomial basis
    qx = onb2_to_poly(pubx_dec, M_fwd)
    qy = onb2_to_poly(puby_dec, M_fwd)

    # Step 3: Verify points on curve
    g_ok = check_on_curve(gx, gy)
    q_ok = check_on_curve(qx, qy)

    return {
        'chk': cert.get('chk'),
        'basep_dec': basep,
        'basep_hex': f'{basep:08X}',
        'gx': f'{gx:029X}',
        'gy': f'{gy:029X}',
        'qx': f'{qx:029X}',
        'qy': f'{qy:029X}',
        'g_on_curve': g_ok,
        'q_on_curve': q_ok,
        'pubx_onb2': pubx_dec,
        'puby_onb2': puby_dec,
    }


def print_solver_params(cert_data, index, total):
    """Print solver-ready parameters for a certificate."""
    d = cert_data
    g_status = "OK" if d['g_on_curve'] else "FAIL!"
    q_status = "OK" if d['q_on_curve'] else "FAIL!"

    print(f"\n  Certificate #{index} / {total}")
    print(f"  {'=' * 58}")
    if d['chk']:
        print(f"  Chk        : 0x{d['chk']}")
    print(f"  BaseP      : 0x{d['basep_hex']}  ({d['basep_dec']})")
    print(f"  G.x (poly) : {d['gx']}  [{g_status}]")
    print(f"  G.y (poly) : {d['gy']}")
    print(f"  Q.x (poly) : {d['qx']}  [{q_status}]")
    print(f"  Q.y (poly) : {d['qy']}")

    if not d['g_on_curve'] or not d['q_on_curve']:
        print(f"  *** WARNING: Point NOT on curve! Check conversion. ***")


def print_server_cmd(cert_data, index):
    """Print server launch command for this certificate."""
    d = cert_data
    print(f"\n  # Server launch command for Certificate #{index}:")
    print(f"  python -u server.py --port 32754 --data-dir . \\")
    print(f"    --cert {index} --codename CERT{index} \\")
    print(f"    --gx {d['gx']} --gy {d['gy']} \\")
    print(f"    --qx {d['qx']} --qy {d['qy']} \\")
    print(f"    --basep {d['basep_hex']}")


def generate_cert_json(cert_data, output_path, source_file=None):
    """Generate a server-ready JSON cert file.

    Format matches what server.py expects with --cert-file:
    {
        "name": "...",
        "basep": "D98C1DD4",
        "chk": "4C21D9C7",
        "flag": "0x50",
        "qx": "0CD5F853558C9D91B60FC6B2BD82F",
        "qy": "0C6F5611A2907B04FA448D1726296",
        "gx": "1C9757AE696A79A416C41C8554FA3",
        "gy": "0656595406BF2F9D110D5ED161CBB",
        "dp_bits": 25
    }
    """
    d = cert_data
    name = source_file or "unknown"
    # Strip extension for clean name
    name = os.path.splitext(name)[0] + f"_cert{d.get('index', 0)}"

    cert_json = {
        "name": name,
        "basep": d['basep_hex'],
        "chk": d.get('chk', '00000000'),
        "flag": d.get('flag', '0x00'),
        "qx": d['qx'],
        "qy": d['qy'],
        "gx": d['gx'],
        "gy": d['gy'],
        "dp_bits": 25
    }

    with open(output_path, 'w') as f:
        json.dump(cert_json, f, indent=2)

    print(f"  Cert JSON written to: {output_path}")
    return cert_json


def print_c_array(all_certs):
    """Print C array format for embedding in solver source."""
    print(f"\n  // Solver certificate table ({len(all_certs)} certificates)")
    print(f"  static const char *certs[][5] = {{")
    for i, d in enumerate(all_certs):
        comma = "," if i < len(all_certs) - 1 else ""
        chk_comment = f' Chk={d["chk"]}' if d['chk'] else ''
        print(f'    /* Cert {i}{chk_comment} */ {{ "{d["basep_hex"]}", '
              f'"{d["gx"]}", "{d["gy"]}", '
              f'"{d["qx"]}", "{d["qy"]}" }}{comma}')
    print(f"  }};")


# ================================================================
# Collision Resolver — Preflight End-to-End Test
# ================================================================
# Verifies that the SAME algorithm used by server.py can correctly
# extract k from all types of synthetic collisions.
# With v2.3.8 canonicalization, only d=0 positive matters in production,
# but we test all types for completeness.
# ================================================================

ORDER = 0x000000FFFFFFFFFFFFFFFDBF91AF6DEA73

def _compute_frobenius_lambda():
    """Compute Frobenius eigenvalue λ where λ²-λ+2≡0 (mod ORDER)."""
    neg7 = (-7) % ORDER
    sqrt_neg7 = pow(neg7, (ORDER + 1) // 4, ORDER)
    if (sqrt_neg7 * sqrt_neg7) % ORDER != neg7:
        sqrt_neg7 = (ORDER - sqrt_neg7) % ORDER
    inv2 = pow(2, ORDER - 2, ORDER)
    lam = ((1 + sqrt_neg7) * inv2) % ORDER
    if (lam * lam - lam + 2) % ORDER != 0:
        lam = ((1 - sqrt_neg7) * inv2) % ORDER
    assert (lam * lam - lam + 2) % ORDER == 0, "Lambda computation failed"
    return lam

FROBENIUS_LAMBDA = _compute_frobenius_lambda()


def _ec_canon_x(x):
    """Frobenius orbit canonical x: min(x, x^2, x^4, ..., x^(2^112))."""
    best = x; best_i = 0; cur = x
    for i in range(1, 113):
        cur = gf2_sqr(cur)
        if cur < best: best = cur; best_i = i
    return best, best_i


def _verify_solution(k, gx, gy, qx, qy):
    """Verify k*G == Q. Returns k, ORDER-k, or None."""
    rx, ry = bp_ec_mul(k, gx, gy)
    if rx == qx and ry == qy:
        return k
    neg_k = (ORDER - k) % ORDER
    rx, ry = bp_ec_mul(neg_k, gx, gy)
    if rx == qx and ry == qy:
        return neg_k
    return None


def _try_resolve_collision(a_new, b_new, a_old, b_old, frob_new, frob_old, gx, gy, qx, qy):
    """Frobenius-aware collision resolver — MUST match server.py exactly.
    Returns (verified_k, frob_d) or (None, -1)."""
    # d=0: positive
    db0 = (b_old - b_new) % ORDER
    if db0 != 0:
        k0 = ((a_new - a_old) * pow(db0, ORDER - 2, ORDER)) % ORDER
        v = _verify_solution(k0, gx, gy, qx, qy)
        if v is not None:
            return v, 0

    # d=0: negation (P_new = -P_old, same x since -(x,y)=(x,x+y))
    db0_neg = (b_old + b_new) % ORDER
    if db0_neg != 0:
        da0_neg = (a_new + a_old) % ORDER
        k0_neg = ((ORDER - da0_neg) * pow(db0_neg, ORDER - 2, ORDER)) % ORDER
        v = _verify_solution(k0_neg, gx, gy, qx, qy)
        if v is not None:
            return v, 0

    # Frobenius rotation d
    d = (frob_old - frob_new) % 113
    if d == 0:
        return None, -1

    lam_d = pow(FROBENIUS_LAMBDA, d, ORDER)
    sa_old = (lam_d * a_old) % ORDER
    sb_old = (lam_d * b_old) % ORDER

    # d, positive
    db_pos = (b_new - sb_old) % ORDER
    if db_pos != 0:
        k_pos = ((sa_old - a_new) * pow(db_pos, ORDER - 2, ORDER)) % ORDER
        v = _verify_solution(k_pos, gx, gy, qx, qy)
        if v is not None:
            return v, d

    # d, negation
    db_neg = (sb_old + b_new) % ORDER
    if db_neg != 0:
        da_neg = (sa_old + a_new) % ORDER
        k_neg = ((ORDER - da_neg) * pow(db_neg, ORDER - 2, ORDER)) % ORDER
        v = _verify_solution(k_neg, gx, gy, qx, qy)
        if v is not None:
            return v, d

    # Reverse d
    d2 = 113 - d
    lam_d2 = pow(FROBENIUS_LAMBDA, d2, ORDER)
    sa_new = (lam_d2 * a_new) % ORDER
    sb_new = (lam_d2 * b_new) % ORDER

    db_pos2 = (b_old - sb_new) % ORDER
    if db_pos2 != 0:
        k_pos2 = ((sa_new - a_old) * pow(db_pos2, ORDER - 2, ORDER)) % ORDER
        v = _verify_solution(k_pos2, gx, gy, qx, qy)
        if v is not None:
            return v, d2

    db_neg2 = (sb_new + b_old) % ORDER
    if db_neg2 != 0:
        da_neg2 = (sa_new + a_old) % ORDER
        k_neg2 = ((ORDER - da_neg2) * pow(db_neg2, ORDER - 2, ORDER)) % ORDER
        v = _verify_solution(k_neg2, gx, gy, qx, qy)
        if v is not None:
            return v, d2

    return None, -1


def run_collision_resolver_test(gx, gy, qx, qy, k_secret=None):
    """End-to-end collision resolver test with known k.

    If k_secret is provided, uses it directly. Otherwise generates a random k
    and computes Q = k*G (ignoring qx/qy).

    Tests ALL collision types the server can encounter:
      1. d=0, positive (main case with v2.3.8 canonical DPs)
      2. d=0, negation
      3. Frobenius d>0
      4. Trivial negation rejection
      5. Edge case k=1
      6. Edge case k=ORDER-1

    Returns True if all tests pass.
    """
    if k_secret is None:
        k_secret = random.randint(2, ORDER - 2)
        qx, qy = bp_ec_mul(k_secret, gx, gy)

    passed = 0
    failed = 0

    def check(name, result_k, expected_k):
        nonlocal passed, failed
        ok = result_k is not None and (
            result_k == expected_k or result_k == (ORDER - expected_k) % ORDER)
        if ok:
            passed += 1
        else:
            failed += 1
        status = "PASS" if ok else "FAIL"
        print(f"    [{status}] {name}")
        if not ok:
            got = f"0x{result_k:X}" if result_k else "None"
            print(f"           Expected: 0x{expected_k:X}")
            print(f"           Got:      {got}")

    print(f"\n  --- Collision Resolver Test (k=0x{k_secret:X}) ---")

    # TEST 1: d=0 positive — THE MAIN CASE for v2.3.8
    a1 = random.randint(1, ORDER - 1)
    b1 = random.randint(1, ORDER - 1)
    b2 = random.randint(1, ORDER - 1)
    while b2 == b1:
        b2 = random.randint(1, ORDER - 1)
    a2 = (a1 + (b1 - b2) * k_secret) % ORDER
    k_found, _ = _try_resolve_collision(a1, b1, a2, b2, 0, 0, gx, gy, qx, qy)
    check("d=0 positive (v2.3.8 main case)", k_found, k_secret)

    # TEST 2: d=0 negation — P_new = -P_old with independent walks
    a_old = random.randint(1, ORDER - 1)
    b_old = random.randint(1, ORDER - 1)
    delta_b = random.randint(1, ORDER - 1)
    delta_a = (ORDER - (delta_b * k_secret) % ORDER) % ORDER
    a_new = (ORDER - a_old + delta_a) % ORDER
    b_new = (ORDER - b_old + delta_b) % ORDER
    k_found, _ = _try_resolve_collision(a_new, b_new, a_old, b_old, 0, 0, gx, gy, qx, qy)
    check("d=0 negation (P_new = -P_old)", k_found, k_secret)

    # TEST 3: Frobenius d=37
    a1 = random.randint(1, ORDER - 1)
    b1 = random.randint(1, ORDER - 1)
    d_frob = 37
    lam_d = pow(FROBENIUS_LAMBDA, d_frob, ORDER)
    b_new3 = random.randint(1, ORDER - 1)
    a_new3 = ((lam_d * a1) % ORDER + ((lam_d * b1) % ORDER - b_new3) * k_secret) % ORDER
    k_found, _ = _try_resolve_collision(a_new3, b_new3, a1, b1, 0, d_frob, gx, gy, qx, qy)
    check("Frobenius d=37 (orbit shift)", k_found, k_secret)

    # TEST 4: Trivial negation (a,-a,b,-b) — MUST be rejected
    a_triv = random.randint(1, ORDER - 1)
    b_triv = random.randint(1, ORDER - 1)
    k_found, _ = _try_resolve_collision(
        (ORDER - a_triv) % ORDER, (ORDER - b_triv) % ORDER,
        a_triv, b_triv, 0, 0, gx, gy, qx, qy)
    is_trivial = k_found is None
    if is_trivial:
        passed += 1
    else:
        failed += 1
    print(f"    [{'PASS' if is_trivial else 'FAIL'}] Trivial negation correctly rejected")

    # TEST 5: Edge case k=1
    k_one = 1
    qx1, qy1 = bp_ec_mul(k_one, gx, gy)
    a1 = random.randint(1, ORDER - 1)
    b1 = random.randint(1, ORDER - 1)
    b2 = random.randint(1, ORDER - 1)
    a2 = (a1 + (b1 - b2) * k_one) % ORDER
    k_found, _ = _try_resolve_collision(a1, b1, a2, b2, 0, 0, gx, gy, qx1, qy1)
    check("Edge case k=1", k_found, k_one)

    # TEST 6: Edge case k=ORDER-1
    k_max = ORDER - 1
    qxm, qym = bp_ec_mul(k_max, gx, gy)
    a1 = random.randint(1, ORDER - 1)
    b1 = random.randint(1, ORDER - 1)
    b2 = random.randint(1, ORDER - 1)
    a2 = (a1 + (b1 - b2) * k_max) % ORDER
    k_found, _ = _try_resolve_collision(a1, b1, a2, b2, 0, 0, gx, gy, qxm, qym)
    check("Edge case k=ORDER-1", k_found, k_max)

    print(f"    Resolver: {passed}/{passed+failed} PASS")
    return failed == 0


def run_self_test(M_fwd, M_inv=None):
    """Verify with multiple known certificates."""
    all_pass = True

    # Test 1: reg3.exe Cert 0 (known Q.x)
    print("\n  [TEST 1] reg3.exe Certificate #0 (Q.x known)")
    print(f"  {'-' * 50}")
    cert = {
        'chk': '17003A92',
        'basep': 329258825,  # 0x13A01749
        'pubx_dec': 5982961868475898498840227435341221,
        'puby_dec': 3721525483680864215735640318793288,
    }
    result = convert_certificate(cert, M_fwd, M_inv)
    if result is None:
        print("  FAILED: Could not convert certificate")
        all_pass = False
    else:
        expected_qx = '05E9A1BB1FCF4A0C69ADF8DE84B7B'
        match = result['qx'] == expected_qx
        print(f"  Q.x match: {match}  G on curve: {result['g_on_curve']}  Q on curve: {result['q_on_curve']}")
        if match and result['g_on_curve'] and result['q_on_curve']:
            print(f"  TEST 1: PASS")
        else:
            print(f"  TEST 1: FAIL")
            all_pass = False

    # Test 2: GivCurve Certificate (known G.x, G.y, Q.x, Q.y from solved project)
    print(f"\n  [TEST 2] GivCurve (keygenme v2.0) — full G and Q verification")
    print(f"  {'-' * 50}")
    cert_giv = {
        'chk': '4C21D9C7',
        'basep': 3649838548,  # 0xD98C1DD4
        'pubx_dec': 8660193695681404012753461596398848,
        'puby_dec': 5438096443774117516227186195288976,
    }
    result_giv = convert_certificate(cert_giv, M_fwd, M_inv)
    if result_giv is None:
        print("  FAILED: Could not convert certificate")
        all_pass = False
    else:
        # Known correct values (verified with Armadillo and server)
        exp_gx = '1C9757AE696A79A416C41C8554FA3'
        exp_gy = '0656595406BF2F9D110D5ED161CBB'
        exp_qx = '0CD5F853558C9D91B60FC6B2BD82F'
        exp_qy = '0C6F5611A2907B04FA448D1726296'

        gx_ok = result_giv['gx'] == exp_gx
        gy_ok = result_giv['gy'] == exp_gy
        qx_ok = result_giv['qx'] == exp_qx
        qy_ok = result_giv['qy'] == exp_qy

        print(f"  G.x match: {gx_ok}  G.y match: {gy_ok}")
        print(f"  Q.x match: {qx_ok}  Q.y match: {qy_ok}")
        print(f"  G on curve: {result_giv['g_on_curve']}  Q on curve: {result_giv['q_on_curve']}")

        if gx_ok and gy_ok and qx_ok and qy_ok:
            print(f"  TEST 2: PASS")
        else:
            print(f"  TEST 2: FAIL")
            if not gy_ok:
                # Check if it's the negation
                gen_gy = int(result_giv['gy'], 16)
                ref_gy = int(exp_gy, 16)
                gen_gx = int(result_giv['gx'], 16)
                if (gen_gy ^ ref_gy) == gen_gx:
                    print(f"  NOTE: G.y is the NEGATION of expected — root swap detection may be wrong")
            all_pass = False

    # Test 3: Collision resolver (using GivCurve G and Q)
    if result_giv and all_pass:
        print(f"\n  [TEST 3] Collision resolver end-to-end (6 subtests)")
        print(f"  {'-' * 50}")
        gx = int(result_giv['gx'], 16)
        gy = int(result_giv['gy'], 16)
        qx = int(result_giv['qx'], 16)
        qy = int(result_giv['qy'], 16)
        resolver_ok = run_collision_resolver_test(gx, gy, qx, qy)
        if resolver_ok:
            print(f"  TEST 3: PASS")
        else:
            print(f"  TEST 3: FAIL")
            all_pass = False

    # Summary
    print(f"\n  {'=' * 50}")
    if all_pass:
        print(f"  ALL SELF-TESTS: PASS")
    else:
        print(f"  SOME SELF-TESTS: FAIL")
    return all_pass


def main():
    parser = argparse.ArgumentParser(
        description="AKT Log to Solver Parameter Converter\n"
                    "Converts Armadillo Key Tool certificate logs to solver-ready parameters.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  akt_to_solver.py cert.log                    Convert all certificates
  akt_to_solver.py cert.log --server-cmd       Include server launch commands
  akt_to_solver.py cert.log --c-array          Output C array for solver source
  akt_to_solver.py cert.log --json             Output as JSON
  akt_to_solver.py --test                      Run self-test with known values"""
    )
    parser.add_argument("logfile", nargs="?", help="AKT log file to parse")
    parser.add_argument("--test", action="store_true", help="Run self-test")
    parser.add_argument("--server-cmd", action="store_true", help="Output server launch commands")
    parser.add_argument("--c-array", action="store_true", help="Output C array format")
    parser.add_argument("--json", action="store_true", help="Output as JSON")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    parser.add_argument("--output-cert", "-o", metavar="FILE",
                        help="Generate server-ready JSON cert file")
    parser.add_argument("--cert-index", "-i", type=int, default=0,
                        help="Certificate index to export (default: 0)")

    args = parser.parse_args()

    if not args.logfile and not args.test:
        parser.print_help()
        print("\nError: provide an AKT log file or use --test")
        sys.exit(1)

    print("=" * 62)
    print("  AKT to Solver — Certificate Parameter Converter")
    print("  Curve: y^2 + xy = x^3 + x^2 + 1 over GF(2^113)")
    print("=" * 62)

    # Build ONB2 conversion matrices (BOTH directions needed!)
    M_fwd, M_inv = build_conversion_matrices()

    # Self-test
    if args.test:
        ok = run_self_test(M_fwd, M_inv)
        if not ok:
            sys.exit(1)
        if not args.logfile:
            print(f"\n{'=' * 62}")
            return

    # Parse log file
    if args.logfile:
        print(f"\n  Parsing: {args.logfile}")
        certs, meta = parse_akt_log(args.logfile)

        if meta:
            if 'project_id' in meta:
                print(f"  Project:   {meta['project_id']}")
            if 'timestamp' in meta:
                print(f"  Timestamp: {meta['timestamp']}")

        print(f"  Found {len(certs)} certificate(s)")

        if not certs:
            print("  ERROR: No certificates found in log file!")
            sys.exit(1)

        # Convert all certificates
        all_converted = []
        for i, cert in enumerate(certs):
            print(f"\n  Processing certificate {i}... (BaseP=0x{cert['basep']:08X})")
            result = convert_certificate(cert, M_fwd, M_inv, verbose=args.verbose)
            if result:
                all_converted.append(result)
                print_solver_params(result, i, len(certs))
                if args.server_cmd:
                    print_server_cmd(result, i)
            else:
                print(f"  ERROR: Failed to convert certificate {i}")

        # C array output
        if args.c_array and all_converted:
            print_c_array(all_converted)

        # JSON output
        if args.json and all_converted:
            print(f"\n  JSON output:")
            # Clean up for JSON (remove non-serializable fields)
            json_out = []
            for d in all_converted:
                entry = {
                    'basep': d['basep_hex'],
                    'gx': d['gx'],
                    'gy': d['gy'],
                    'qx': d['qx'],
                    'qy': d['qy'],
                }
                if d['chk']:
                    entry['chk'] = d['chk']
                json_out.append(entry)
            print(json.dumps(json_out, indent=2))

        # Generate cert JSON file
        if args.output_cert and all_converted:
            idx = args.cert_index
            if idx >= len(all_converted):
                print(f"  ERROR: Certificate index {idx} out of range (0-{len(all_converted)-1})")
            else:
                source = meta.get('source_file', os.path.basename(args.logfile))
                all_converted[idx]['index'] = idx
                all_converted[idx]['flag'] = certs[idx].get('flag', '0x00')
                cert_json = generate_cert_json(all_converted[idx], args.output_cert, source)

                # Verification summary
                print(f"\n  === PREFLIGHT VERIFICATION ===")
                d = all_converted[idx]
                checks = [
                    ("G on curve", d['g_on_curve']),
                    ("Q on curve", d['q_on_curve']),
                    ("G != O (not infinity)", int(d['gx'], 16) != 0),
                    ("Q != O (not infinity)", int(d['qx'], 16) != 0),
                    ("G != Q (distinct points)", d['gx'] != d['qx'] or d['gy'] != d['qy']),
                    ("BaseP non-zero", d['basep_dec'] != 0),
                ]
                all_ok = True
                for name, ok in checks:
                    status = "PASS" if ok else "FAIL"
                    if not ok: all_ok = False
                    print(f"  [{status}] {name}")

                # Collision resolver preflight
                if all_ok:
                    print(f"\n  === COLLISION RESOLVER PREFLIGHT ===")
                    gx_int = int(d['gx'], 16)
                    gy_int = int(d['gy'], 16)
                    qx_int = int(d['qx'], 16)
                    qy_int = int(d['qy'], 16)
                    resolver_ok = run_collision_resolver_test(gx_int, gy_int, qx_int, qy_int)
                    if not resolver_ok:
                        all_ok = False

                if all_ok:
                    print(f"\n  PREFLIGHT: ALL CHECKS PASSED (geometry + resolver)")
                    print(f"  Cert file ready for server: {args.output_cert}")
                else:
                    print(f"\n  PREFLIGHT: FAILED — DO NOT USE THIS CERT FILE!")

        # Summary
        print(f"\n  {'=' * 58}")
        ok_count = sum(1 for d in all_converted if d['g_on_curve'] and d['q_on_curve'])
        print(f"  Summary: {ok_count}/{len(all_converted)} certificates verified on curve")

        if ok_count == len(all_converted):
            print(f"  All parameters ready for solver!")
        else:
            print(f"  WARNING: Some certificates failed verification!")

    print(f"\n{'=' * 62}")
    print(f"  Done.")
    print(f"{'=' * 62}")


if __name__ == "__main__":
    main()
