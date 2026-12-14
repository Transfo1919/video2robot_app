"""
Convertit le results.pkl de PromptHMR (multi-personnes, format joblib) en un
fichier .pt "façon GVHMR" que GMR (scripts/gvhmr_to_robot.py) sait charger.

Pourquoi ce shim existe :
PromptHMR (scripts/demo_video.py) ne produit pas un fichier SMPL-X "AMASS-style"
(pose_body/root_orient/trans/betas en .npz) que scripts/smplx_to_robot.py de GMR
attend. Il produit un results.pkl multi-personnes trackées. Le plus simple et le
plus robuste est donc de reformater les données de la personne trackée en le
format que GMR sait déjà lire nativement pour GVHMR (scripts/gvhmr_to_robot.py),
plutôt que d'essayer de fabriquer un faux fichier AMASS.

Format de sortie attendu par GMR
(general_motion_retargeting/utils/smpl.py::load_gvhmr_pred_file) :
    torch.load(output_pt) -> {
        "smpl_params_global": {
            "body_pose":     tensor (N, 63)  # 21 joints, axis-angle
            "betas":         tensor (1, 10)  # seule la ligne 0 est utilisée (puis paddée a 16 en interne par GMR)
            "global_orient": tensor (N, 3)
            "transl":        tensor (N, 3)
        }
    }

Format d'entrée produit par PromptHMR (pipeline/pipeline.py), par personne
trackée (clé = track id, entier) :
    results['people'][tid]['smplx_world'] = {
        "pose":  (N, >=66) axis-angle plat ; joint 0 = global_orient, joints 1..21 = body_pose
        "shape": (N, 10) ou (1, 10)  betas
        "trans": (N, 3)  translation globale
    }
    results['people'][tid]['frames'] = (N,) indices de frame où la personne est visible
"""
import argparse

import joblib
import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_pkl", required=True,
                         help="results.pkl produit par PromptHMR (scripts/demo_video.py)")
    parser.add_argument("--output_pt", required=True,
                         help="chemin de sortie du .pt façon GVHMR (a passer ensuite a "
                              "gvhmr_to_robot.py --gvhmr_pred_file)")
    parser.add_argument("--track_id", type=int, default=None,
                         help="id de la personne trackee a extraire "
                              "(par defaut : celle avec le plus de frames, generalement le sujet principal)")
    args = parser.parse_args()

    data = joblib.load(args.results_pkl)
    people = data.get("people") or {}
    if not people:
        raise RuntimeError(f"Aucune personne trackee dans {args.results_pkl}")

    track_id = args.track_id
    if track_id is None:
        track_id = max(people.keys(), key=lambda k: len(people[k]["frames"]))
        print(f"[shim] track_id non fourni -> {track_id} choisi automatiquement "
              f"({len(people[track_id]['frames'])} frames, ids disponibles : {list(people.keys())})")
    elif track_id not in people:
        raise RuntimeError(f"track_id {track_id} absent, disponibles : {list(people.keys())}")

    smplx_w = people[track_id]["smplx_world"]
    pose = np.asarray(smplx_w["pose"])    # (N, >=66)
    shape = np.asarray(smplx_w["shape"])  # (N,10) ou (1,10)
    trans = np.asarray(smplx_w["trans"])  # (N,3)

    if pose.shape[-1] < 66:
        raise RuntimeError(f"pose a une dimension inattendue {pose.shape}, >=66 attendu "
                            f"(joint0=global_orient + joints1..21=body_pose)")

    global_orient = pose[:, 0:3]
    body_pose = pose[:, 3:66]  # 21 joints * 3 = 63

    betas = shape[0] if shape.ndim == 2 else shape
    betas = np.asarray(betas[:10], dtype=np.float32).reshape(1, -1)

    fake_gvhmr_output = {
        "smpl_params_global": {
            "body_pose": torch.tensor(body_pose, dtype=torch.float32),
            "betas": torch.tensor(betas, dtype=torch.float32),
            "global_orient": torch.tensor(global_orient, dtype=torch.float32),
            "transl": torch.tensor(trans, dtype=torch.float32),
        }
    }

    torch.save(fake_gvhmr_output, args.output_pt)
    print(f"[shim] {pose.shape[0]} frames extraites (track_id={track_id}) -> {args.output_pt}")


if __name__ == "__main__":
    main()
