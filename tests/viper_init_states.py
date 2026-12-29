import shutil
from pathlib import Path

from pytest_cases import fixture

from viperleed_jax.from_state import run_viperleed_initialization

DATA_PATH = Path(__file__).parent / 'test_data'

INPUTS_CU_111_DYNAMIC_LMAX = DATA_PATH / 'Cu_111' / 'dynamic_l_max'
INPUTS_CU_111_FIXED_LMAX = DATA_PATH / 'Cu_111' / 'fixed_l_max'
INPUTS_FE2O3_012_CONVERGED = DATA_PATH / 'Fe2O3_012' / 'converged'
INPUTS_FE2O3_012_UNRELAXED = DATA_PATH / 'Fe2O3_012' / 'unrelaxed'
INPUTS_FE3O4_111 = DATA_PATH / 'Fe3O4_111'
INPUTS_IR_100_2x1_O = DATA_PATH / 'Ir_100_2x1_O' / 'start'
INPUTS_IR_100_2x2_O = DATA_PATH / 'Ir_100_2x2_O'
INPUTS_PT_111_10x10_TE = DATA_PATH / 'Pt_111_10x10_Te' / 'converged'
INPUTS_PT2575_O_3x1 = DATA_PATH / 'Pt25Rh75_O_3x1'


@fixture
def state_cu_111_dynamic_l_max():
    return run_viperleed_initialization(INPUTS_CU_111_DYNAMIC_LMAX)


@fixture
def state_cu_111_fixed_l_max():
    return run_viperleed_initialization(INPUTS_CU_111_FIXED_LMAX)


@fixture
def state_fe2o3_012_converged():
    return run_viperleed_initialization(INPUTS_FE2O3_012_CONVERGED)


@fixture
def state_fe2o3_012_unrelaxed():
    return run_viperleed_initialization(INPUTS_FE2O3_012_UNRELAXED)


@fixture
def state_fe3o4_111():
    return run_viperleed_initialization(INPUTS_FE3O4_111)


@fixture
def state_ir_100_2x2_o(tmp_path_factory):
    """Return p4m Ir(100)-p(2x2)-O, which has atoms linked only along z."""
    path = tmp_path_factory.mktemp('ir_100_2x2_o')
    shutil.copytree(INPUTS_IR_100_2x2_O, path, dirs_exist_ok=True)
    # Same elements as the 2x1 structure
    for name in ('PHASESHIFTS', 'VIBROCC'):
        shutil.copy(INPUTS_IR_100_2x1_O / name, path)
    return run_viperleed_initialization(path)


@fixture
def state_pt_111_10x10_te():
    return run_viperleed_initialization(INPUTS_PT_111_10x10_TE)

@fixture
def init_state_pt25rh75_o_3x1():
    return run_viperleed_initialization(INPUTS_PT2575_O_3x1)
