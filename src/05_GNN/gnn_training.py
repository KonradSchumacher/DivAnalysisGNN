import copy
import torch
from data import Batch
import time

def split_batch(batch: Batch, chunk_size: int = 1200) -> list[Batch]:
    B = batch.firm_x.size(0)
    if B <= chunk_size:
        return [batch]
    perm = torch.randperm(B)
    chunks = []
    for start in range(0, B, chunk_size):
        idx = perm[start : start + chunk_size]
        chunks.append(Batch(
            firm_x=batch.firm_x[idx],
            ctx_x=batch.ctx_x,
            ctx_mask=batch.ctx_mask,
            firm_to_ctx=batch.firm_to_ctx[idx],
            fwd_resid=batch.fwd_resid[:, idx] if batch.fwd_resid is not None else None,
            fwd_ret=batch.fwd_ret[idx] if batch.fwd_ret is not None else None,
        ))
    return chunks

def train_gnn(model, criterion, optimizer, train_batches, val_batches, device, scheduler,
              epochs=100, patience=15, chunk_size=1200):
    torch.cuda.empty_cache()
    best_val_loss = float("inf")
    best_weights = None
    no_improve = 0
    history = {"train_loss": [], "val_loss": []}

    for epoch in range(1, epochs + 1):
        t0 = time.time()

        # --- A) TRAINING ---
        model.train()
        train_loss_sum = 0.0

        for idx in torch.randperm(len(train_batches)).tolist():
            chunks = split_batch(train_batches[idx], chunk_size)
            n_chunks = len(chunks)
            optimizer.zero_grad(set_to_none=True)
            month_loss = 0.0

            for ch in chunks:
                b = ch.to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(b)
                out_fp32 = {k: (v.float() if torch.is_tensor(v) else v) for k, v in out.items()}
                loss, _ = criterion(out_fp32, b)
                (loss / n_chunks).backward()
                month_loss += loss.item() / n_chunks
                del b, out, out_fp32, loss  # VRAM sofort freigeben

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss_sum += month_loss

        avg_train_loss = train_loss_sum / len(train_batches)

        # --- B) VALIDIERUNG (ebenfalls in Chunks -> verhindert VRAM-Spike!) ---
        model.eval()
        val_loss_sum = 0.0
        with torch.no_grad():
            for val_batch in val_batches:
                v_chunks = split_batch(val_batch, chunk_size)
                for v_ch in v_chunks:
                    b = v_ch.to(device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out = model(b)
                    out_fp32 = {k: (v.float() if torch.is_tensor(v) else v) for k, v in out.items()}
                    v_loss, _ = criterion(out_fp32, b)
                    val_loss_sum += v_loss.item() / len(v_chunks)
                    del b, out, out_fp32, v_loss

        avg_val_loss = val_loss_sum / len(val_batches)
        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)

        if epoch % 5 == 0 or epoch == 1:
            dt = time.time() - t0
            lr_now = optimizer.param_groups[0]["lr"]
            print(
                f"Epoch {epoch:03d} | Train: {avg_train_loss:.5f} | Val: {avg_val_loss:.5f} "
                f"| LR: {lr_now:.2e} | {dt:.1f}s",
                flush=True,
            )

        # --- C) EARLY STOPPING (Gewichte auf CPU sichern!) ---
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early Stopping in Epoche {epoch}! Bester Val Loss: {best_val_loss:.5f}", flush=True)
                break

        # --- D) LEARNING RATE SCHEDULER (einmal pro Epoche) ---
        if scheduler is not None:
            scheduler.step()

    if best_weights is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_weights.items()})
    return model, history