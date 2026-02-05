from collections import deque
import torch
import numpy as np

class AbnormalDetector:
    def __init__(self, lstm_model, seq_len=4, persist=3):
        self.lstm = lstm_model
        self.seq_buffer = deque(maxlen=seq_len)
        self.score_buffer = deque(maxlen=persist)

    def lstm_score(self, feature_vector):
        self.seq_buffer.append(feature_vector)

        if len(self.seq_buffer) < self.seq_buffer.maxlen:
            return 0.0

        seq = torch.tensor(self.seq_buffer, dtype=torch.float32).unsqueeze(0)
        recon = self.lstm(seq)
        return torch.mean((seq - recon) ** 2).item()

    def is_abnormal(self, final_score, threshold=3.0):
        self.score_buffer.append(final_score)
        if len(self.score_buffer) < 3:
            return False
        return all(s >= threshold for s in self.score_buffer)
