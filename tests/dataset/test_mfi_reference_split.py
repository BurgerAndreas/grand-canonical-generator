import numpy as np

from scripts.evaluation.eval_mfi_methane import reference_frames


def test_reference_frames_use_the_requested_chain_split(tmp_path):
    np.savez(
        tmp_path / "mfi_methane_gcmc.npz",
        positions=np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]),
        offsets=np.array([0, 1, 2]),
        counts=np.array([1, 1]),
        box_lengths_A=np.array([10.0, 10.0, 10.0]),
    )
    (tmp_path / "framework.pdb").write_text("ATOM 1 O MFI 0.0 0.0 0.0\n")
    (tmp_path / "frames.csv").write_text(
        "pressure_bar,chain,split,frame_start,frame_stop\n"
        "50,0,train,0,1\n"
        "50,1,val,1,2\n"
    )

    current = reference_frames(tmp_path, 50.0)
    legacy = reference_frames(tmp_path, 50.0, split_scheme="pressure_heldout_v1")

    assert [frame[0, 0] for frame in current] == [1.0, 2.0]
    assert [frame[0, 0] for frame in legacy] == [2.0]
