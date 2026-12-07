from datasets import build_heterodata_from_root
## TODO : PLEASE DEV ON THIS

if __name__ == "__main__":
    data,metadata = build_heterodata_from_root(root="godata/dixit")
    print(data)