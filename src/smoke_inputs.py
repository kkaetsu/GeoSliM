"""Small deterministic fixtures for verifying data interfaces without distributing third-party data."""
import numpy as np


def create_fixtures(path):
    path.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(5713)
    for group, prefix in (("general", "a"), ("prepro", "b")):
        n = 48
        np.savez_compressed(path/f"protein_{group}.npz",
                            chain_id=[f"{prefix}{i:03d}_A" for i in range(n)],
                            degrees=rng.uniform(0,360,(n,2)), aa=list("ACDE"*12))
    windows, embeddings = {}, {}
    for suffix, n in (("",16),("val_",8),("test_",8)):
        windows[suffix+"target"] = rng.uniform(0,2*np.pi,(n,8)).astype(np.float32)
        for side in ("source","target"):
            x = rng.normal(size=(n,8))
            embeddings[suffix+side] = (x/np.linalg.norm(x,axis=1,keepdims=True)).astype(np.float32)
    np.savez_compressed(path/"sidechainnet_phi_psi_window_512d.npz",**windows,
                        dim=8,window_length=4,stride=64,max_windows_per_chain=8,
                        angle_names=["phi","psi"],angle_indices=[0,1])
    np.savez_compressed(path/"ag_news_bge_large_en_v1_5_business_to_sports.npz",**embeddings)
