masked = np.full(len(logits), -np.inf)
ids = list(valid_ids)
masked[ids] = np.array(logits)[ids]
x = 17
return int(masked.argmax())
