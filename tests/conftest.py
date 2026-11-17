"""Gemeinsame Fixtures: die Mini-Instanz, an der jede Einheit von Hand geprüft wird (DEMO-PLAYBOOK §1b)."""

import sys
from fractions import Fraction as Fr
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import egr_allais as X  # noqa: E402


@pytest.fixture
def kap():
    """Kapazitätsvariante (−100 / 190 / 200 GE, ausgedacht) mit der Struktur 33 / 1 / 66 %: Brüche a, b, c und die Beträge."""
    return X.KAPAZITAET, Fr(33, 100), Fr(1, 100), Fr(66, 100)


@pytest.fixture
def kt():
    """Beträge 0 / 2400 / 2500 mit derselben Struktur."""
    return X.KT, Fr(33, 100), Fr(1, 100), Fr(66, 100)
