import numpy as np
from llm_sdk import Small_LLM_Model

model = Small_LLM_Model()
ids = model.encode("The capital of France is")[0].tolist()
logits = np.array(model.get_logits_from_input_ids(ids))

print(len(ids), logits.shape)
for token_id in np.argsort(logits)[-10:][::-1]:
    print(token_id, logits[token_id])
