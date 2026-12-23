"""
Experiment with different configurations of the RAG model.
"""

import argparse
import itertools
import json
import logging
import os
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch
import torch.optim as optim
import wandb
import yaml
from datasets import Dataset
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup, set_seed

from config import Config
from data import RagDataset, get_ragdataset
from eval import AnswerEvaluator, RetrievalEvaluator
from losses import get_loss
from preprocessing import get_preprocessor
from rag_model import ClassicRagModel, RagModel, VanillaRagModel, get_ragmodel
from util import Timer

# from sklearn.metrics import ndcg_score
WANDB_PARENT_DIR = Config.OUTPUT_ROOT
LOG_DIR = Config.LOG_ROOT / "experiments"
LOG_DIR.mkdir(parents=True, exist_ok=True)

# https://stackoverflow.com/questions/38531786/capturewarnings-set-to-true-doesnt-capture-warnings
logging.captureWarnings(True)  # save content of warning.warn
# FORMATTER = "%(asctime)s - [%(filename)s:%(lineno)d] - %(levelname)s: %(message)s"
LOG_FORMATTE = "%(asctime)s - %(levelname)s: %(message)s"
logging.basicConfig(
    filename=LOG_DIR / "experiment.log",
    level=logging.DEBUG,
    format=LOG_FORMATTE,
    encoding="utf-8",
)
logging.getLogger("absl").setLevel(logging.WARNING)
# TODO lazy logging in all files


class Experiment:
    def __init__(self, conf: dict):

        self.conf = conf

        set_seed(conf["experiment"]["seed"])

        self.save_dir = Path(conf["experiment"]["save_dir"])
        self.save_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.save_dir / "exp.log"
        logger = logging.getLogger()

        # Find and close the existing handlers
        # need to copy the list since we are modifying it during iteration
        for handler in logger.handlers.copy():
            # if isinstance(handler, logging.FileHandler):
            handler.close()
            logger.removeHandler(handler)
        # Set up a new FileHandler with the specified log path
        filehandler = logging.FileHandler(log_path, encoding="utf-8")
        filehandler.setFormatter(logging.Formatter(LOG_FORMATTE))
        logger.addHandler(filehandler)
        # also log to console
        streamhandler = logging.StreamHandler()
        streamhandler.setFormatter(logging.Formatter(LOG_FORMATTE))
        logger.addHandler(streamhandler)
        logger.setLevel(conf["experiment"]["log_level"])

        if conf["wandb"]["mode"] == "online":
            wandb.login(key=os.getenv("WANDB_API_KEY"))
        self.wandb_run: wandb.Run = wandb.init(
            project="RAG2",
            mode=conf["wandb"]["mode"],
            config=conf,
            dir=WANDB_PARENT_DIR,
            name=conf["experiment"]["name"],
        )

        logging.info("------Starting Experiment------")
        logging.info("Experiment configuration: %s", conf)
        logging.info("Wandb run id: %s", self.wandb_run.id)
        currtime = datetime.now().strftime("%Y%m%d-%H%M%S")
        conf_save_dir = self.save_dir / "conf"
        conf_save_dir.mkdir(parents=True, exist_ok=True)
        save_path = conf_save_dir / f"{currtime}.json"
        with open(save_path, "w") as f:
            json.dump(conf, f, indent=4)
        save_path = conf_save_dir / f"{currtime}.yaml"
        with open(save_path, "w") as f:
            yaml.dump(conf, f)
        logging.info("Configuration saved to %s", save_path)

        # TODO could impr efficiency if the train data and test data are from same dataset.
        self.train_dataset = get_ragdataset(
            name=conf["dataset"]["train_name"],
            train_size=conf["dataset"]["train_size"],
            test_size=1,  # not used
            seed=conf["experiment"]["seed"],
        )

        if conf["train_emb"]["enable"]:
            self.preprocessor = get_preprocessor(
                name=conf["train_emb"]["preprocessor"],
                seed=conf["experiment"]["seed"],
                metric=conf["train_emb"]["metric"],
                max_num_docs=conf["train_emb"]["topk"],
            )

        self.test_datasets: list[RagDataset] = []
        test_names = conf["dataset"].get("test_names", [])
        if len(test_names) != 0:
            test_sizes = conf["dataset"]["test_sizes"]
            assert len(test_names) == len(test_sizes)
            for name, size in zip(test_names, test_sizes):
                self.test_datasets.append(
                    get_ragdataset(
                        name=name,
                        train_size=1,  # not used
                        test_size=size,
                        seed=conf["experiment"]["seed"],
                    )
                )
        self.rag_model = get_ragmodel(
            name=conf["rag"]["name"],
            gen_name=conf["rag"]["generator"],
            retr_name=conf["rag"]["retriever"],
            relv_name=conf["rag"]["relv_scorer"],
            gen_kwargs=conf["rag"].get("gen_kwargs", {}),
            retr_kwargs=conf["rag"].get("retr_kwargs", {}),
            relv_kwargs=conf["rag"].get("relv_kwargs", {}),
        )

        self.retrieval_evaluator = RetrievalEvaluator()
        self.answer_evaluator = AnswerEvaluator()

        if conf["rag"]["name"] == "noretr":
            self.eval_func = self.eval_noretrieval
        elif conf["rag"]["name"] == "classic":
            self.eval_func = self.eval_classicrag
        elif conf["rag"]["name"] == "vanilla":
            self.eval_func = self.eval_vanillarag
        else:
            raise ValueError(f"Unsupported RAG model: {conf['rag']['name']}")

    def run(self):
        """
        Run the RAG model on a set of questions.
        """
        timecost = {}

        # TODO: improve efficiency
        # methods like DPR build index twice while prepare training data and eval data separately,
        # however, the index could be re-used if the documents are the same.

        # Evaluation before training
        # set seed again since the self.eval() involves the generation of answers
        # the following results might be different between cache and non-cache
        with Timer("eval_before_train", True):
            with Timer("load_ragmodel", True):
                self.rag_model.load()
            for test_dataset in self.test_datasets:
                with Timer(f"load_test_data|{test_dataset.name}", True):
                    test_dataset.load()

                with Timer(f"eval_before_train|{test_dataset.name}", True):
                    test_data = test_dataset.data["test"]
                    res = self.eval_func(
                        test_data,
                        documents=test_dataset.documents,
                        emb_n_retrs=self.conf["eval"]["emb_n_retrs"],
                        emb_batch_size=self.conf["eval"]["emb_batch_size"],
                        rag_n_retrs=self.conf["eval"]["rag_n_retrs"],
                        rag_batch_size=self.conf["eval"]["rag_batch_size"],
                        wandb_step=0,
                        wandb_prefix=f"{test_dataset.name}.",
                        n_examples_to_log=self.conf["eval"]["n_examples_to_log"],
                        seed=self.conf["experiment"]["seed"],
                    )
                    prefix_res = {f"{test_dataset.name}|{k}": v for k, v in res.items()}
                    self.wandb_run.log(prefix_res, step=0)
        timecost["time_eval_before"] = Timer.recorder["eval_before_train"]

        with Timer("prep_trainemb", True):
            # timecost["time_load_train_data"] = timer.duration
            if not self.conf["train_emb"]["enable"]:
                logging.info("Training embedding model is disabled.")
            else:
                self.train_dataset.load()
                train_data: Dataset = self.train_dataset.data["train"]
                val_data: Dataset = self.train_dataset.data["validation"]
                logging.info("Train, Val: %s", (len(train_data), len(val_data)))
                # TODO considering whether train_val_split first or the preprocessing first.
                emb_train_data = self.preprocessor.preprocess(
                    train_data,
                    full_docs=self.train_dataset.documents,
                    model=self.rag_model,
                )
                emb_val_data = self.preprocessor.preprocess(
                    val_data,
                    full_docs=self.train_dataset.documents,
                    model=self.rag_model,
                )
        timecost["time_prep_trainemb"] = Timer.recorder["prep_trainemb"]

        # Training
        with Timer("train_emb", True):
            if not self.conf["train_emb"]["enable"]:
                logging.info("Training embedding model is disabled. Skip training.")
            else:
                self.train_emb(
                    emb_train_data,
                    emb_val_data,
                    prep_name=self.conf["train_emb"]["preprocessor"],
                    num_epochs=self.conf["train_emb"]["num_epochs"],
                    batch_size=self.conf["train_emb"]["batch_size"],
                    lr_scheduler=self.conf["train_emb"]["lr_scheduler"],
                    num_warmup_steps=self.conf["train_emb"]["num_warmup_steps"],
                    gradient_accumulation_steps=self.conf["train_emb"][
                        "gradient_accumulation_steps"
                    ],
                    max_grad_norm=self.conf["train_emb"]["max_grad_norm"],
                )
        timecost["time_train_emb"] = Timer.recorder["train_emb"]

        # Evaluation after training
        # re-build the index after training if we train the retriever/embedding model
        with Timer("eval_after_train", True):
            finalstep = self.conf["train_emb"]["num_epochs"]
            for test_dataset in self.test_datasets:
                if test_dataset.data is None:
                    with Timer(f"load_test_data|{test_dataset.name}", True):
                        test_dataset.load()

                with Timer(f"eval_after_train|{test_dataset.name}", True):
                    test_data = test_dataset.data["test"]
                    res = self.eval_func(
                        test_data,
                        documents=test_dataset.documents,
                        emb_n_retrs=self.conf["eval"]["emb_n_retrs"],
                        emb_batch_size=self.conf["eval"]["emb_batch_size"],
                        rag_n_retrs=self.conf["eval"]["rag_n_retrs"],
                        rag_batch_size=self.conf["eval"]["rag_batch_size"],
                        wandb_step=finalstep,
                        wandb_prefix=f"{test_dataset.name}.",
                        n_examples_to_log=self.conf["eval"]["n_examples_to_log"],
                        seed=self.conf["experiment"]["seed"],
                    )
                    prefix_res = {f"{test_dataset.name}|{k}": v for k, v in res.items()}
                    self.wandb_run.log(prefix_res, step=finalstep)
        timecost["time_eval_after"] = Timer.recorder["eval_after_train"]

        timecost["time_total"] = sum(timecost.values())
        logging.info(f"Total time cost: {timecost['time_total']:.2f}s")
        tmptime = {k: round(v, 2) for k, v in timecost.items()}
        logging.info(f"Time cost details: {tmptime}")
        self.wandb_run.log(timecost, step=self.conf["train_emb"]["num_epochs"])
        self.wandb_run.finish()

    def train_emb(
        self,
        train_data: Dataset,
        val_data: Dataset,
        num_epochs=5,
        batch_size=8,
        lr_scheduler=None,
        num_warmup_steps: float | int = None,
        gradient_accumulation_steps=1,
        max_grad_norm: float = None,
        prep_name: str = None,
    ):
        """
        Train the embedding model on the training data.
        """

        retriever = self.rag_model.retriever
        lr = self.conf["train_emb"]["learning_rate"]
        if retriever.ques_model is retriever.doc_model:
            params = retriever.ques_model.parameters()
        else:
            params = itertools.chain(
                retriever.ques_model.parameters(), retriever.doc_model.parameters()
            )

        if self.conf["train_emb"]["optimizer"] == "adamw":
            optimizer = optim.AdamW(params, lr=lr)
        elif self.conf["train_emb"]["optimizer"] == "adam":
            optimizer = optim.Adam(params, lr=lr)
        else:
            raise ValueError(
                f"Unsupported optimizer: {self.conf['train_emb']['optimizer']}"
            )

        # learning rate linearly increases (0 to lr) and then decreases (lr to 0)
        num_training_steps = int(num_epochs * len(train_data) // batch_size)
        if num_warmup_steps is None:
            pass
        elif 0 < num_warmup_steps <= 1:
            num_warmup_steps = int(num_warmup_steps * num_training_steps)
        else:
            num_warmup_steps = int(num_warmup_steps)

        scheduler = None
        if lr_scheduler is None:
            pass
        elif lr_scheduler == "linear":
            scheduler = get_linear_schedule_with_warmup(
                optimizer,
                num_warmup_steps=num_warmup_steps,
                num_training_steps=num_training_steps,
            )
        else:
            raise ValueError(f"Unsupported lr_scheduler: {lr_scheduler}")

        loss_fn = get_loss(
            name=self.conf["train_emb"]["loss"],
            **self.conf["train_emb"].get("loss_kwargs", {}),
        )

        def calc_loss(batch_data: dict) -> torch.Tensor:
            if prep_name == "replug":
                ls_docs, _ = retriever.retrieve(questions=batch_data["query"])
                sim_scores = retriever.calc_sim(
                    # questions=batch_data["question"],
                    questions=batch_data["query"],
                    ls_docs=ls_docs,
                )
                doc_scores = []
                with torch.no_grad():
                    for question, docs, answers in zip(
                        batch_data["query"], ls_docs, batch_data["answers"]
                    ):
                        inputs = self.rag_model.generator.prep_inputs(
                            questions=[question] * len(docs),
                            documents=docs,
                        ).to(self.rag_model.generator.generator.device)
                        doc_scores.append(
                            self.rag_model.generator.calc_ansproba_givenctx(
                                inputs,
                                answer=answers[0],  # only best answer
                            )[0]
                        )
                doc_scores = torch.vstack(doc_scores).to(
                    device=sim_scores.device, dtype=sim_scores.dtype
                )
                loss = loss_fn.forward(sim_scores, doc_scores)
            elif prep_name == "replug_s":
                sim_scores = retriever.calc_sim(
                    # questions=batch_data["question"],
                    questions=batch_data["query"],
                    ls_docs=batch_data["docs4trainemb"],
                )
                doc_scores = torch.tensor(batch_data["doc_scores"]).to(
                    device=sim_scores.device, dtype=sim_scores.dtype
                )
                loss = loss_fn.forward(sim_scores, doc_scores)
            else:
                sim_scores = retriever.calc_sim(
                    # questions=batch_data["question"],
                    questions=batch_data["query"],
                    ls_docs=batch_data["docs4trainemb"],
                )
                loss = loss_fn.forward(sim_scores)
            return loss

        # TODO early stopping
        best_model_dir = self.save_dir / "rag_retriever"

        @torch.no_grad()
        def eval_retr(best_val_loss=float("inf")) -> tuple[float, float]:
            retriever.eval()
            val_losses = []
            for batch_data in tqdm(
                val_data.iter(batch_size=batch_size),
                desc="Validating",
                total=int(val_data.num_rows / batch_size),
                unit="batch",
            ):
                loss = calc_loss(batch_data)
                val_losses.append(loss.item())
            avg_val_loss = sum(val_losses) / len(val_losses)
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                retriever.save_state_dict(best_model_dir)
                logging.info(f"New best model saved to {best_model_dir}")

            return best_val_loss, avg_val_loss

        best_val_loss, curr_val_loss = eval_retr(best_val_loss=float("inf"))
        logging.info(
            f"Iter 0/{num_epochs}, Train loss: NaN, Val loss: {best_val_loss:.4f}"
        )
        self.wandb_run.log(
            {
                "epoch": 0,
                "train_loss": None,
                "val_loss": curr_val_loss,
            },
            step=0,
        )

        for i_epoch in range(num_epochs):
            # if True:
            #     # for debug, loading trained model directly
            #     # currently need to manually comment and uncomment this part
            #     logging.info("Instead of training, load the best model directly from %s", best_model_dir)
            #     break
            losses = []

            retriever.train()
            for step, batch_data in tqdm(
                enumerate(train_data.iter(batch_size=batch_size)),
                desc="Training",
                total=int(train_data.num_rows / batch_size),
            ):
                loss = calc_loss(batch_data)
                losses.append(loss.item())

                # loss is averaged over each batch internally
                # when using gradient accumulation, need to further average the loss
                # though it is not necessary for training, but more correct mathmatically for the gradient
                loss = loss / gradient_accumulation_steps

                loss.backward()

                if (step + 1) % gradient_accumulation_steps == 0:
                    # gradient_accumulation_steps is used for simulating large batch size when GPU memory is limited
                    # clip_grad_norm_ is to prevent exploding gradients, e.g. negative sample is very similar to query
                    if max_grad_norm is not None:
                        torch.nn.utils.clip_grad_norm_(
                            optimizer.param_groups[0]["params"], max_norm=max_grad_norm
                        )
                    optimizer.step()
                    if scheduler is not None:
                        scheduler.step()
                    optimizer.zero_grad()

            train_loss = sum(losses) / len(losses)

            # Evaluate the retriever on the validation data
            best_val_loss, curr_val_loss = eval_retr(best_val_loss=best_val_loss)

            logging.info(
                f"Iter {i_epoch + 1}/{num_epochs}, Train loss: {train_loss:.4f}"
                + f", Val loss: {curr_val_loss:.4f}"
            )
            self.wandb_run.log(
                {
                    "epoch": i_epoch + 1,
                    "train_loss": train_loss,
                    "val_loss": curr_val_loss,
                },
                step=i_epoch + 1,
            )

        retriever.load_state_dict(best_model_dir)

        retriever.eval()


    @torch.inference_mode()
    def eval_vanillarag(
        self,
        data: Dataset,
        documents: list[dict],
        emb_n_retrs=(1, 5, 10, 20, 50, 100),
        emb_batch_size=32,
        rag_n_retrs=(1, 5, 10),
        rag_batch_size=4,
        wandb_prefix="",
        wandb_step=0,
        n_examples_to_log: int = 5,
        seed=42,
    ):
        """
        Evaluate both retrieval and generation. Using the top-largek retrieved result as the cache of the top-smallerk.
        But for generation, it is independent for each rag_n_retr and it typically for the RAG method that combines retrieved documents
        and only generate one answer.

        """
        set_seed(seed)
        rag_model: VanillaRagModel = self.rag_model
        if rag_model.generator.generator is None:
            rag_model.generator.load()
        retriever = rag_model.retriever
        if retriever.ques_model is None or retriever.doc_model is None:
            retriever.load()
        retriever.eval()
        retriever.build_index(documents)
        assert max(emb_n_retrs) >= max(rag_n_retrs)

        metric_scores: list[dict] = []
        i4wandblog = 0
        if n_examples_to_log is None:
            n_examples_to_log = 0
        n_examples_to_log = min(n_examples_to_log, len(data))
        examples_to_log = defaultdict(list)

        # max_n_retr is used for efficiency
        # retr top-1 and top-10[0] has not difference
        max_emb_n_retrs = max(emb_n_retrs)

        metric_scores = []

        for batch_data in tqdm(
            data.iter(batch_size=emb_batch_size),
            desc="Evaluating",
            total=int(data.num_rows / emb_batch_size),
            unit="batch",
        ):

            max_ls_nn_docs, max_ls_sim_scores = retriever.retrieve(
                questions=batch_data["question"],
                n_neighbors=max_emb_n_retrs,
            )

            d_ragnnetr_anss = {}
            for n_retr in rag_n_retrs:
                ls_docs = max_ls_nn_docs[:, :n_retr]
                answers = rag_model.generate(
                    questions=batch_data["question"],
                    n_neighbors=n_retr,
                    ls_docs=ls_docs,
                    sim_scores=max_ls_sim_scores[:, :n_retr],
                    batch_size=rag_batch_size,
                    max_new_tokens=256,
                )
                d_ragnnetr_anss[n_retr] = answers

            for i_inbatch, (ground_anss, ground_docs, max_nn_docs) in enumerate(
                zip(
                    batch_data["answers"],
                    batch_data["documents"],
                    max_ls_nn_docs,
                )
            ):
                tmpres = {}
                retrieved = [d["id"] for d in max_nn_docs]
                relevant = [d["id"] for d in ground_docs]
                for k in emb_n_retrs:
                    tmpres.update(
                        self.retrieval_evaluator.evaluate(
                            retrieved=retrieved,
                            relevant=relevant,
                            k=k,
                        )
                    )

                for n_retr in rag_n_retrs:
                    ans = d_ragnnetr_anss[n_retr][i_inbatch]
                    tmpres.update(
                        self.answer_evaluator.evaluate(
                            cands=[ans],  # only one answer
                            refs=ground_anss,
                            k=n_retr,
                        )
                    )

                if i4wandblog < n_examples_to_log:
                    examples_to_log["example_id"].append(i4wandblog)
                    i4wandblog += 1
                    examples_to_log["question"].append(
                        batch_data["question"][i_inbatch]
                    )
                    examples_to_log["ground_answers"].append(ground_anss)
                    examples_to_log["ground_docs"].append(
                        [
                            {"id": d["id"], "title": d["title"], "text": d["text"]}
                            for d in ground_docs
                        ]
                    )

                    examples_to_log["retrieved_docs"].append(
                        [
                            {"id": d["id"], "title": d["title"], "text": d["text"]}
                            for d in max_nn_docs[:10]
                        ]
                    )

                    for n_retr in rag_n_retrs:
                        examples_to_log[f"rag_ans@{n_retr}"].append(
                            d_ragnnetr_anss[n_retr][i_inbatch]
                        )

                metric_scores.append(tmpres)

        df = pd.DataFrame(metric_scores)
        avg_metric_score = df.mean().to_dict()
        rounded = {k: round(v, 4) for k, v in avg_metric_score.items()}
        logging.info("Average Metrics: %s", rounded)
        self.wandb_run.log(
            {
                f"{wandb_prefix}examples": wandb.Table(
                    columns=list(examples_to_log.keys()),
                    data=list(zip(*examples_to_log.values())),
                ),
                f"{wandb_prefix}metrics": wandb.Table(dataframe=df),
            },
            step=wandb_step,
        )
        return avg_metric_score

    @torch.inference_mode()
    def eval_noretrieval(
        self,
        data: Dataset,
        documents: list[dict] = None,
        emb_n_retrs=(1, 5, 10, 20, 50, 100),
        emb_batch_size=32,
        rag_n_retrs=(1, 5, 10),
        rag_batch_size=4,
        wandb_prefix="",
        wandb_step=0,
        n_examples_to_log: int = 5,
        seed=42,
    ):
        """
        Evaluate both retrieval and generation. Using the top-largek retrieved result as the cache of the top-smallerk.
        But for generation, it is independent for each rag_n_retr and it typically for the RAG method that combines retrieved documents
        and only generate one answer.
        """

        set_seed(seed)
        rag_model: RagModel = self.rag_model
        if rag_model.generator.generator is None:
            rag_model.generator.load()

        metric_scores: list[dict] = []
        i4wandblog = 0
        if n_examples_to_log is None:
            n_examples_to_log = 0
        n_examples_to_log = min(n_examples_to_log, len(data))
        examples_to_log = defaultdict(list)

        metric_scores = []

        for batch_data in tqdm(
            data.iter(batch_size=emb_batch_size),
            desc="Evaluating",
            total=int(data.num_rows / emb_batch_size),
            unit="batch",
        ):

            answers = rag_model.generate(
                questions=batch_data["question"],
                n_neighbors=None,
                ls_docs=None,
                sim_scores=None,
                batch_size=rag_batch_size,
                max_new_tokens=256,
            )

            for question, ground_anss, ground_docs, ans in zip(
                batch_data["question"],
                batch_data["answers"],
                batch_data["documents"],
                answers,
            ):
                tmpres = {}
                retrieved = []
                relevant = [d["id"] for d in ground_docs]
                for k in emb_n_retrs:
                    tmpres.update(
                        self.retrieval_evaluator.evaluate(
                            retrieved=retrieved,
                            relevant=relevant,
                            k=k,
                        )
                    )

                for n_retr in rag_n_retrs:
                    tmpres.update(
                        self.answer_evaluator.evaluate(
                            cands=[ans],  # only one answer
                            refs=ground_anss,
                            k=n_retr,
                        )
                    )

                if i4wandblog < n_examples_to_log:
                    examples_to_log["example_id"].append(i4wandblog)
                    i4wandblog += 1
                    examples_to_log["question"].append(question)
                    examples_to_log["ground_answers"].append(ground_anss)
                    examples_to_log["ground_docs"].append(
                        [
                            {"id": d["id"], "title": d["title"], "text": d["text"]}
                            for d in ground_docs
                        ]
                    )

                    examples_to_log[f"rag_ans"].append(ans)

                metric_scores.append(tmpres)

        df = pd.DataFrame(metric_scores)
        avg_metric_score = df.mean().to_dict()
        rounded = {k: round(v, 4) for k, v in avg_metric_score.items()}
        logging.info("Average Metrics: %s", rounded)
        self.wandb_run.log(
            {
                f"{wandb_prefix}examples": wandb.Table(
                    columns=list(examples_to_log.keys()),
                    data=list(zip(*examples_to_log.values())),
                ),
                f"{wandb_prefix}metrics": wandb.Table(dataframe=df),
            },
            step=wandb_step,
        )
        return avg_metric_score


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "conf",
        type=str,
        default="../conf/test.yaml",
        help="Path to the configuration file.",
    )
    args = parser.parse_args()

    with open(args.conf, "r") as f:
        conf: dict = yaml.safe_load(f)

    exp = Experiment(conf=conf)
    exp.run()


if __name__ == "__main__":
    main()
