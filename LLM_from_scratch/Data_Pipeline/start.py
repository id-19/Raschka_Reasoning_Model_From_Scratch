from argparse import ArgumentParser as ArgParser
import torch

def rpad_inputs(input, desired_dim):
    if input.size()[-1] != desired_dim:
        curr_dim = input.size()[-1]
        pad_dim = desired_dim - curr_dim
        return torch.nn.functional.pad(input, pad=(0, pad_dim), mode='constant', value=-1)
    return input

class MyDataset:
    def __init__(self, text, tokenizer, max_length, stride):
        tokens = tokenizer(text)
        print(tokens[:10])
        self.tokens = torch.tensor(data=tokens)
        self.max_length = max_length
        self.stride = stride

        # Store as (input, label) tuples
        slices = []
        for i in range(0, len(self.tokens)-2, stride):
            slice = self.tokens[i:i + self.max_length + 1]
            assert len(slice) > 1
            slices.append(slice)


        self.slices = torch.stack(slices, dim=0)

class MyDataLoader:
    def __init__(self, dataset, device):
        self.dataset = dataset
        self.size = len(self.dataset.inputs)
        self.device = device

    def next(self, batch_size):
        tok_ids = torch.randint(low=0, high=self.size, size=(batch_size, ))
        tok_slices = [self.dataset.slices[i] for i in tok_ids]
        tok_ins = [rpad_inputs(i[:-1], self.max_length).to(self.device) for i in tok_slices]
        tok_outs = tok_slices[:, -1].to(self.device)

        return (tok_ins, tok_outs)

def main():
    file_path = "/Users/id19/Programming/Data/long-doc-text.txt"
    tokeniser = lambda x:[ord(i) for i in x]
    dset = MyDataset(open(file_path).read(1000), tokeniser, max_length=5, stride=1)
    dloader = MyDataLoader(dset, device='cpu')
    for i in range(5):
        print(dloader.next(4))

main()
