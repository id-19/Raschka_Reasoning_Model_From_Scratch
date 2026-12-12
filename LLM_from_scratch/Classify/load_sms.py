"""
The file is structured as: <ham/spam><space><the email text>

Implement a streaming dataloader. With the contract, pre-load the first batch.
Return rectangular batches
"""

import torch
import tiktoken

class DataLoader:
    def __init__(self, file_path, batch_nham, batch_nspam):
        self.file_path = file_path
        self.curr_batch = []
        self.ham_buffer = []
        self.spam_buffer = []
        self.file_pos = 0
        self.batch_nham = batch_nham
        self.batch_nspam = batch_nspam
        self._populate_curr_batch()


    def _populate_curr_batch(self):
        if len(self.ham_buffer) + len(self.spam_buffer) != 0:
            nham = min(len(self.ham_buffer), self.batch_nham)
            nspam = min(len(self.spam_buffer), self.batch_nspam)
            self.curr_batch.extend(self.ham_buffer[:])
        with open(self.file_path) as file:
            nham, nspam = 0,0
            for line in file:
                cl = line.rstrip(" \n").split()
                label = cl[0]
                text = ' '.join(cl[1:])
                if label == 'ham':
                    if nham < self.batch_nham:
                        self.curr_batch.append((label, text))
                        nham += 1
                    else:
                        self.ham_buffer.append(text)
                elif label == 'spam':
                    if nspam < self.batch_nspam:
                        self.curr_batch.append((label, text))
                        nspam += 1
                    else:
                        self.spam_buffer.append(text)
                if nham == self.batch_nham and nspam == self.batch_nspam:
                    break
            self.file_pos =
