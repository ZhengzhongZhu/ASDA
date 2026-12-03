"""SCCL encoder trained with the original GROK.py two-stage control flow."""
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from dataloader.dataloader import unshuffle_loader
from learner.contrastive_utils import PairConLoss
# Import the untouched upstream GROK/GRPO.py. GROK_DIR is inserted first
# because GRPO.py intentionally uses its original same-directory imports.
GROK_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "GROK")
if GROK_DIR not in sys.path:
    sys.path.insert(0, GROK_DIR)

from GRPO import (  # noqa: E402
    evaluate_actions,
    kmeans,
    scatter,
    select_actions_multi_policy,
    train_policy_network_multi_policy,
    update_replay_buffer_multi_policy,
)


def clustering_accuracy(true_labels, pred_labels):
    """Clustering ACC after optimal Hungarian matching."""
    true_labels = np.asarray(true_labels)
    pred_labels = np.asarray(pred_labels)
    _, true_ids = np.unique(true_labels, return_inverse=True)
    _, pred_ids = np.unique(pred_labels, return_inverse=True)
    contingency = np.zeros(
        (pred_ids.max() + 1, true_ids.max() + 1), dtype=np.int64)
    np.add.at(contingency, (pred_ids, true_ids), 1)
    rows, cols = linear_sum_assignment(contingency, maximize=True)
    return float(contingency[rows, cols].sum() / len(true_ids))


class SCCLvTrainer:
    def __init__(self, model, tokenizer, optimizer, train_loader, args, device,
                 policy_models, optimizers_policy, replay_buffers):
        self.model = model
        self.tokenizer = tokenizer
        self.optimizer = optimizer
        self.train_loader = train_loader
        self.args = args
        self.device = device
        self.policy_models = policy_models
        self.optimizers_policy = optimizers_policy
        self.replay_buffers = replay_buffers
        self.contrast_loss = PairConLoss(
            temperature=args.contrastive_temperature)
        print(f"***** Initialize headless SCCL, "
              f"temp={args.contrastive_temperature}, eta={args.eta}")

    def get_batch_token(self, text):
        return self.tokenizer.batch_encode_plus(
            list(text), max_length=self.args.max_length,
            return_tensors="pt", padding="max_length", truncation=True)

    def prepare_transformer_input(self, batch):
        keys = (["text", "text"] if self.args.augtype == "virtual"
                else ["text", "augmentation_1", "augmentation_2"])
        feats = [self.get_batch_token(batch[key]) for key in keys]
        input_ids = torch.stack([feat["input_ids"] for feat in feats], dim=1)
        masks = torch.stack([feat["attention_mask"] for feat in feats], dim=1)
        return input_ids.to(self.device), masks.to(self.device),batch["label"]

    def _contrastive_outputs(self, input_ids, attention_mask,selected):
        outputs = self.model(
            input_ids, attention_mask, task_type=self.args.augtype)
        if self.args.augtype == "virtual":
            original, augmented = outputs
            pair_a, pair_b = original, augmented

        else:
            original, pair_a, pair_b = outputs
            fea = torch.cat([pair_a.unsqueeze(1), pair_b.unsqueeze(1)], dim=1)
        feat_a, feat_b = self.model.contrast_logits(pair_a, pair_b)
        fea = torch.cat([feat_a.unsqueeze(1), feat_b.unsqueeze(1)], dim=1)
         losses= self.contrast_loss(feat_a, feat_b)

        #
        return original, loss

    def pre_train(self):
        """GROK.py pre-training stage, using SCCL's instance-CL objective."""
        print(f"\nPre-training SCCL for {self.args.max_iter + 1} iterations")
        iterator = iter(self.train_loader)
        self.model.train()
        for step in range(self.args.max_iter + 1):
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(self.train_loader)
                batch = next(iterator)
            _, losses = self._contrastive_outputs(
                *self.prepare_transformer_input(batch))
            loss =losses
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            if self.args.print_freq > 0 and (
                    step % self.args.print_freq == 0
                    or step == self.args.max_iter):
                print(f"[pre-train {step}] loss={loss:.6f}")

    def fine_tune_structure(self, epoch, state, best_cluster=None):
        """SCCL counterpart of GROK.py fine_tune_structure.

        Centers are temporary tensors produced by the previous GROK decision;
        they are not model parameters, so SCCL still has no clustering head.
        """
        use_guidance = best_cluster is not None and epoch > 1
        cluster_centers = None
        cluster_labels = None
        if use_guidance:
            cluster_labels, cluster_centers, _ = kmeans(
                X=state, num_clusters=best_cluster,
                distance="euclidean", device=self.device)
            cluster_centers = cluster_centers.detach()
            cluster_labels = cluster_labels.detach()

        self.model.train()
        total_loss = 0.0
        for batch in self.train_loader:
            original, losses = self._contrastive_outputs(
                *self.prepare_transformer_input(batch))
            loss =  losses

            if use_guidance:
                indices = batch["index"].to(
                    cluster_labels.device, dtype=torch.long)
                targets = cluster_labels[indices].to(
    device=original.device,
    dtype=torch.long
)
                logits = -torch.cdist(
                    original, cluster_centers, p=2).pow(2)
                logits = logits / self.args.cluster_temperature
                consistency_loss = F.cross_entropy(logits, targets)
                loss = loss + self.args.cluster_loss_weight * consistency_loss

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            total_loss += float(loss.detach())

        print(f"[alignment {epoch}] loss={total_loss / len(self.train_loader):.6f}, "
              f"guided={use_guidance}")

    def encode_dataset(self):
        loader = unshuffle_loader(self.args)
        vectors, labels = [], []
        self.model.eval()
        with torch.no_grad():
            for batch in loader:
                feat = self.get_batch_token(batch["text"])
                embeddings = self.model(
                    feat["input_ids"].to(self.device),
                    feat["attention_mask"].to(self.device),
                    task_type="evaluate")
                vectors.append(embeddings)
                if "label" in batch:
                    labels.append(batch["label"].numpy())
        state = torch.cat(vectors, dim=0)
        true_labels = np.concatenate(labels) if labels else None
        return state, true_labels

    def grok_alignment_stage(self):
        """The RL stage follows GROK.py and calls untouched GRPO.py functions."""
        state, true_labels = self.encode_dataset()

        # Initial State Calculation -- same sequence as GROK.py.
        cluster_num = np.random.randint(0, self.args.maxk - 1) + 2
        predict_labels, _, _ = kmeans(
            X=state, num_clusters=cluster_num,
            distance="euclidean", device=self.device)
        cluster_state = scatter(
            state, predict_labels.clone().detach().to(self.device),
            dim=0, reduce="mean")

        advbest_action_from_previous_round = None
        explored_actions = set()
        prob_model_best_action_from_previous_round = {}
        historical_rewards = []
        k_prob_list = []
        k_advantage_list = []
        prob_best_k_reward_list = []
        periodic_evaluations = []

        print("==================== GROK RL stage ====================")
        epoch = 1
        while epoch <= self.args.fine_tune_alignment_epochs:
            # GROK first fine-tunes the representation, then recomputes state.
            self.fine_tune_structure(
                epoch, state, advbest_action_from_previous_round)
            state, true_labels = self.encode_dataset()

            if advbest_action_from_previous_round is not None:
                new_labels, _, _ = kmeans(
                    X=state,
                    num_clusters=advbest_action_from_previous_round,
                    distance="euclidean", device=self.device)
                cluster_state = scatter(
                    state, new_labels.clone().detach().to(self.device),
                    dim=0, reduce="mean")

            all_k_values, all_actions_prob, model_prob_best_k = (
                select_actions_multi_policy(
                    self.policy_models, state, cluster_state, self.args, epoch,
                    advbest_action_from_previous_round,
                    prob_model_best_action_from_previous_round,
                    explored_actions, maxk=self.args.maxk))

            global_prob_best_k = None
            global_prob_best_prob = -float("inf")
            from GRPO import convert_k_to_action
            for model_name, k_value in model_prob_best_k.items():
                if model_name in all_actions_prob:
                    actions_prob = all_actions_prob[model_name]
                    check_name, action_idx = convert_k_to_action(
                        k_value, maxk=self.args.maxk)
                    if check_name == model_name and action_idx < actions_prob.shape[-1]:
                        probability = actions_prob[0, action_idx].item()
                        if probability > global_prob_best_prob:
                            global_prob_best_prob = probability
                            global_prob_best_k = k_value

            reward_list, cluster_state_list, _, reward_prob_best_k = (
                evaluate_actions(
                    state, all_k_values, global_prob_best_k, self.device,
                    use_structural_reward=False, maxk=self.args.maxk))
            if torch.is_tensor(reward_prob_best_k):
                reward_prob_best_k = reward_prob_best_k.item()
            prob_best_k_reward_list.append(reward_prob_best_k)

            for k_value in all_k_values:
                explored_actions.add(k_value)
            for reward in reward_list:
                historical_rewards.append(reward.clone().detach().cpu())

            best_cluster, _, _ = update_replay_buffer_multi_policy(
                self.replay_buffers, all_actions_prob, reward_list,
                all_k_values, state, cluster_state_list,
                historical_rewards, maxk=self.args.maxk)

            advbest_action_from_previous_round = best_cluster
            prob_model_best_action_from_previous_round = (
                model_prob_best_k.copy())
            k_prob_list.append(global_prob_best_k)
            k_advantage_list.append(best_cluster)

            # Use the current GROK-predicted K for performance evaluation every
            # N rounds. Labels are read only here and never affect K inference.
            if epoch % self.args.evaluation_interval == 0:
                evaluation = self.evaluate_current_k(
                    epoch, state, best_cluster, true_labels)
                periodic_evaluations.append(evaluation)

            for model_name in self.replay_buffers.keys():
                if len(self.replay_buffers[model_name]) > self.args.replay_buffer_size:
                    train_policy_network_multi_policy(
                        {model_name: self.policy_models[model_name]},
                        {model_name: self.optimizers_policy[model_name]},
                        {model_name: self.replay_buffers[model_name]},
                        self.args, self.device)
                    self.replay_buffers[model_name] = []
            epoch += 1

        inferred_k = advbest_action_from_previous_round
        pred_labels, centers, _ = kmeans(
            X=state, num_clusters=inferred_k,
            distance="euclidean", device=self.device)
        return self.save_results(
            state, pred_labels, centers, true_labels, inferred_k,
            k_prob_list, k_advantage_list, prob_best_k_reward_list,
            periodic_evaluations)

    def evaluate_current_k(self, epoch, state, predicted_k, true_labels):
        """Evaluate the current predicted K without feeding labels back."""
        pred_labels, _, _ = kmeans(
            X=state, num_clusters=predicted_k,
            distance="euclidean", device=self.device)
        labels_np = pred_labels.detach().cpu().numpy()
        evaluation = {
            "epoch": int(epoch),
            "predicted_k": int(predicted_k),
        }
        if true_labels is not None:
            evaluation["acc"] = clustering_accuracy(true_labels, labels_np)
            evaluation["nmi"] = float(
                normalized_mutual_info_score(true_labels, labels_np))
            evaluation["ari"] = float(
                adjusted_rand_score(true_labels, labels_np))

        os.makedirs(self.args.resPath, exist_ok=True)
        np.save(
            os.path.join(self.args.resPath, f"pred_labels_epoch_{epoch}.npy"),
            labels_np)
        with open(os.path.join(
                self.args.resPath, f"evaluation_epoch_{epoch}.json"),
                "w", encoding="utf-8") as stream:
            json.dump(evaluation, stream, indent=2)

        if self.args.tensorboard is not None:
            self.args.tensorboard.add_scalar(
                "GROK/predicted_k", predicted_k, epoch)
            for metric in ("acc", "nmi", "ari"):
                if metric in evaluation:
                    self.args.tensorboard.add_scalar(
                        f"GROK/{metric}", evaluation[metric], epoch)
        print(f"[周期评估 epoch={epoch}] " + json.dumps(evaluation))
        return evaluation

    def save_results(self, state, pred_labels, centers, true_labels,
                     inferred_k, k_prob_list, k_advantage_list, reward_history,
                     periodic_evaluations):
        os.makedirs(self.args.resPath, exist_ok=True)
        embeddings_np = state.detach().cpu().numpy()
        labels_np = pred_labels.detach().cpu().numpy()
        centers_np = centers.detach().cpu().numpy()
        np.save(os.path.join(self.args.resPath, "embeddings.npy"), embeddings_np)
        np.save(os.path.join(self.args.resPath, "pred_labels.npy"), labels_np)
        np.save(os.path.join(self.args.resPath, "cluster_centers.npy"), centers_np)
        report = {
            "inferred_k": int(inferred_k),
            "K_prob_list": k_prob_list,
            "K_advantage_list": k_advantage_list,
            "Prob_best_K_reward_list": reward_history,
            "periodic_evaluations": periodic_evaluations,
        }
        if true_labels is not None:
            report["acc"] = clustering_accuracy(true_labels, labels_np)
            report["nmi"] = float(
                normalized_mutual_info_score(true_labels, labels_np))
            report["ari"] = float(
                adjusted_rand_score(true_labels, labels_np))
        with open(os.path.join(self.args.resPath, "result.json"),
                  "w", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2)
        print(f"预测K值: {inferred_k}")
        print(json.dumps(report, indent=2))
        return report

    def train(self):
        self.pre_train()
        return self.grok_alignment_stage()
