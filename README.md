# tinyBC: tiny behavior cloning baselines


## Installation

```bash
pip install tinybc
```

## Recording data

```bash
pip install -e tinybc[xr,piper]
```

```bash
tinybc-xr-record --urdf piper --task-frame link6 --left can0 --right can1 --cameras left 0 right 1 top 2 --path sample_data
```

```bash
cd webxr-record

npm install
npm run dev
```
