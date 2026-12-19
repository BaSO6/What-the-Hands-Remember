"""Isolated minimal-prompt pilot: same simulator state, left versus right.

Does not change the original campaign, policy, adapters, or task definitions.
The geometric endpoint checks are exploratory proxies, not LIBERO success.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
os.environ['LIBERO_CONFIG_PATH'] = str(HERE / 'libero_config')
sys.path.insert(0, str(HERE.parent))
from runtime import (OpenVLARuntime, create_env, official_image, physical_observation,
                     save_checkpoint, restore_checkpoint, perturb_object, seed_all, write_json)
import numpy as np

PROMPTS = {side: 'pick up the black bowl between the plate and the ramekin and place it to the '
           + side + ' of the plate as seen by the camera' for side in ['left', 'right']}


def probs(z):
    z = z.astype(float) - z.max(-1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(-1, keepdims=True)


def diagnostics(policy, env, checkpoint, target, instruction_tokens, camera, out, tag):
    obs, _ = restore_checkpoint(env, checkpoint)
    image = official_image(obs)
    scores = {s: policy.score_fixed_prefix(image, p, instruction_tokens) for s, p in PROMPTS.items()}
    repeat = policy.score_fixed_prefix(image, PROMPTS['left'], instruction_tokens)
    lp, rp = [probs(scores[s]['valid_logits']) for s in ['left', 'right']]
    kl = (lp * (np.log(lp.clip(1e-300)) - np.log(rp.clip(1e-300)))).sum(-1)
    i, j = np.argsort(lp[0])[-2:][::-1]
    responses = {}
    for side in PROMPTS:
        z = []
        for sign in [-1, 1]:
            restore_checkpoint(env, checkpoint)
            obs = perturb_object(env, target, 0, sign * .002)
            z.append(policy.score_fixed_prefix(official_image(obs), PROMPTS[side], instruction_tokens)['valid_logits'])
        dz = (z[1].astype(float) - z[0].astype(float)) / .004
        responses[side] = float(dz[0, i] - dz[0, j])
    write_json(out / f'diagnostic_{tag}.json', {
        'precision': tag, 'prompts': PROMPTS, 'fixed_prefix_tokens': instruction_tokens,
        'candidate_bin_indices': [int(i), int(j)], 'left_to_right_conditional_KL_per_token': kl,
        'identical_prompt_repeat_max_logit_difference': float(np.max(np.abs(repeat['valid_logits'] - scores['left']['valid_logits']))),
        'object_x_central_difference_offset_m': .002, 'log_odds_response_per_m': responses,
        'task_physics_interaction_per_m': responses['right'] - responses['left'],
        'scope': 'Seven fixed-prefix conditional distributions, not joint action KL or task success'})
    np.savez_compressed(out / f'diagnostic_{tag}.npz', image=image, tokens=instruction_tokens,
                        left_logits=scores['left']['valid_logits'], right_logits=scores['right']['valid_logits'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--initial-states', required=True)
    ap.add_argument('--worker', required=True)
    args = ap.parse_args()
    root = HERE / args.worker
    root.mkdir(exist_ok=True)
    if (root / 'protocol.json').exists():
        raise RuntimeError('Use a fresh worker name; never overwrite a previous run')
    write_json(root / 'protocol.json', {'prompts': PROMPTS, 'task_id': 0,
        'initial_states': args.initial_states, 'max_steps': 220, 'seed': 20261108,
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'left_right_frame': 'agentview camera horizontal axis projected onto table plane',
        'endpoint_proxy': {'signed_lateral_min_m': .06, 'planar_distance_range_m': [.10, .24],
                           'max_height_change_m': .04, 'min_peak_lift_m': .03,
                           'min_displacement_m': .04, 'min_eef_distance_m': .08,
                           'stable_final_window': 10},
        'limits': ['Exploratory geometry, not official LIBERO success', 'Three initial states, one model seed',
                   'New placement instructions may be outside the policy training goals',
                   'No experience compression or model adaptation', 'No new BDDL task or oracle feasibility validation']})
    policy = OpenVLARuntime()
    env, task, states = create_env(0)
    camera = env.sim.model.camera_name2id('agentview')
    names = list(env.env.obj_body_id)
    target = next(n for n in env.obj_of_interest if 'bowl' in n)
    plate = next(n for n in names if 'plate' in n)
    records = []
    pending_diagnostics = []
    for init in map(int, args.initial_states.split(',')):
        seed_all(20261108 + init)
        env.reset()
        obs = env.set_init_state(states[init])
        for _ in range(10):
            obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
        out = root / f'init{init:03d}'
        out.mkdir()
        checkpoint = out / 'initial.pkl'
        save_checkpoint(env, checkpoint, {'initial_state': init, 'task': 0})
        initial_image = official_image(obs)
        initial_qpos = env.sim.data.qpos.copy()
        p0 = env.sim.data.body_xpos[env.env.obj_body_id[target]].copy()
        right = env.sim.data.cam_xmat[camera].reshape(3, 3)[:, 0].copy()
        right[2] = 0
        right /= np.linalg.norm(right)
        write_json(out / 'scene.json', {'target': target, 'plate': plate, 'object_names': names,
                                        'camera_right_on_table': right, 'initial_target_position': p0})
        tokens = policy.predict(initial_image, PROMPTS['left'])['token_ids']
        diagnostics(policy, env, checkpoint, target, tokens, camera, out, 'bfloat16')
        pending_diagnostics.append((checkpoint, target, tokens, out))
        for side, prompt in PROMPTS.items():
            obs, _ = restore_checkpoint(env, checkpoint)
            assert np.array_equal(initial_qpos, env.sim.data.qpos)
            assert np.array_equal(initial_image, official_image(obs))
            frames, trajectory = [], []
            peak = float(p0[2])
            for step in range(220):
                im = official_image(obs)
                frames.append(im)
                pred = policy.predict(im, prompt)
                obs, _, official_done, _ = env.step(pred['sent_action'].tolist())
                physical = physical_observation(env, obs)
                pos = env.sim.data.body_xpos[env.env.obj_body_id[target]].copy()
                pp = env.sim.data.body_xpos[env.env.obj_body_id[plate]].copy()
                peak = max(peak, float(pos[2]))
                delta = pos - pp
                lateral = float(delta @ right)
                signed = lateral * (-1 if side == 'left' else 1)
                dist = float(np.linalg.norm(delta[:2]))
                moved = float(np.linalg.norm(pos[:2] - p0[:2]))
                eef_dist = float(np.linalg.norm(pos - obs['robot0_eef_pos']))
                proxy = bool(signed >= .06 and .10 <= dist <= .24 and abs(pos[2] - p0[2]) <= .04
                             and peak - p0[2] >= .03 and moved >= .04 and eef_dist >= .08)
                trajectory.append({'tokens': pred['token_ids'], 'action': pred['sent_action'],
                    'target_position': pos, 'plate_position': pp, 'camera_right_offset_m': lateral,
                    'eef_position': obs['robot0_eef_pos'], 'qpos': physical['qpos'],
                    'proxy': proxy, 'official_original_goal': bool(official_done)})
                if step % 40 == 0:
                    write_json(root / 'status.json', {'status': 'running', 'init': init, 'side': side, 'step': step})
                    print('PROGRESS', init, side, step, 'lateral', lateral, flush=True)
            np.savez_compressed(out / f'{side}_trajectory.npz', **{
                key: np.asarray([row[key] for row in trajectory]) for key in trajectory[0]})
            import imageio.v2 as imageio
            imageio.mimwrite(out / f'{side}.mp4', frames, fps=20, macro_block_size=16)
            last = trajectory[-1]
            result = {'initial_state': init, 'side': side, 'prompt': prompt, 'steps': len(trajectory),
                'initial_image_and_qpos_equal': True, 'target': target, 'plate': plate,
                'final_camera_right_offset_m': last['camera_right_offset_m'],
                'peak_lift_m': peak - float(p0[2]), 'final_target_position': last['target_position'],
                'stable_endpoint_proxy': bool(all(t['proxy'] for t in trajectory[-10:])),
                'ever_original_libero_goal': any(t['official_original_goal'] for t in trajectory),
                'warning': 'Proxy is exploratory; not verified placement success or official benchmark score'}
            records.append(result)
            write_json(out / f'{side}_result.json', result)
            write_json(root / 'results.json', records)
            print('RESULT', json.dumps({k:v for k,v in result.items() if k != 'final_target_position'}), flush=True)
    policy.model.float()
    policy.dtype = policy.torch.float32
    for checkpoint, target, tokens, out in pending_diagnostics:
        diagnostics(policy, env, checkpoint, target, tokens, camera, out, 'float32')
    env.close()
    write_json(root / 'status.json', {'status': 'completed', 'episodes': len(records)})


if __name__ == '__main__':
    main()
