from types import SimpleNamespace

from osdagbridge_core.bridge_types.plate_girder.deckdesign import _cracked_section, _deflection_inertia
from osdagbridge_core.bridge_types.plate_girder.designer import DCREngine
from osdagbridge_core.utils.codes.irc22_2015 import IRC22_2014


# IRC 112 Cl.12.4.2: a slab whose frequent moment stays below cracking deflects on its gross section.
def test_deck_deflection_inertia():
    t, fctm = 230.0, 3.8                                # Mcr = fctm·(1000 t²/6) ≈ 33.5 kN·m/m
    assert _deflection_inertia(28.5, 730, 174, t, fctm, 200000, 34000) == (1000 * t**3 / 12, "uncracked")
    I, state = _deflection_inertia(40.0, 730, 174, t, fctm, 200000, 34000)
    assert state == "cracked" and I == _cracked_section(730, 174, 200000, 34000)[1]


# IS 800 Cl.8.2.2: Md = χLT·βb·Zp·fy/γm0 with the βb used in λLT (Ze/Zp for a slender section).
def test_ltb_uses_beta_b():
    Zp, Ze, fy, g = 45177952.0, 35941904.0, 350.0, 1.1
    r = IRC22_2014.cl_603_3_3_1_buckling_resistance_moment(
        section_class="slender", Zp=Zp, Ze=Ze, fy=fy, gamma_mo=g, Iy=667621683.6, It=11202534.3,
        Iw=606954593685191.1, LLT=35000.0, section_type="welded", E=200000.0, G=76900.0)
    assert abs(r["Mpl_kNm"] - Ze * fy / g / 1e6) < 0.01
    assert abs(r["Mpl_buckling_kNm"] - r["chi_LT"] * r["Mpl_kNm"]) < 1.0


# A failing stiffener check fails the girder; an INFO row never does.
def test_stiffener_failure_fails_girder():
    engine = DCREngine.__new__(DCREngine)
    engine.checks = [SimpleNamespace(check_id=1, dcr=0.6, status="PASS"),
                     SimpleNamespace(check_id=21, dcr=1.18, status="FAIL"),
                     SimpleNamespace(check_id=21, dcr=0.0, status="INFO")]
    assert engine.overall_status() == "FAIL" and engine.n_fail() == 1 and engine.max_dcr() == 1.18
