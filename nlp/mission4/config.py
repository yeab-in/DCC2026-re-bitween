"""Team-wide defaults. Model experiments must reuse the same prepared split."""
from text_features import CLASSES

TARGET_SYMPTOMS = CLASSES
DEFAULT_RANDOM_STATE = 42
DEFAULT_MODEL = 'klue/roberta-base'


def add_training_arguments(parser):
    parser.add_argument('--data_dir', required=True, help='Shared prepared data directory')
    parser.add_argument('--output_dir', required=True, help='Separate directory for this model/run')
    parser.add_argument('--model_name', default=DEFAULT_MODEL)
    parser.add_argument('--revision', help='Optional Hugging Face commit SHA for reproducible model/tokenizer loading')
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--max_length', type=int, default=256)
    parser.add_argument('--stride', type=int, default=64)
    parser.add_argument('--pooling', choices=['max','mean'], default='max', help='Pool chunk logits within each observed prefix')
    parser.add_argument('--learning_rate', type=float, default=2e-5)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--warmup_ratio', type=float, default=0.1)
    parser.add_argument('--prefixes_per_call', type=int, default=6)
    parser.add_argument('--pos_weight_power', type=float, default=0.5)
    parser.add_argument('--seed', type=int, default=DEFAULT_RANDOM_STATE)
    parser.add_argument('--device', default='auto', choices=['auto','cpu','cuda','mps'])
    parser.add_argument('--local_files_only', action='store_true')
    parser.add_argument('--gradient_checkpointing', action='store_true')
    parser.add_argument('--gradient_accumulation_steps',type=int,default=1)
    parser.add_argument('--save_every_steps',type=int,default=1000,help='Save resumable state every N optimizer updates')
    parser.add_argument('--save_every_seconds',type=int,default=900,help='Also save after this many seconds, at the next optimizer boundary')
    parser.add_argument('--resume',action='store_true',help='Continue the last atomically saved training state')
    parser.add_argument('--max_train_rows',type=int,help='Smoke test only: limits calls, never the shared split')
    parser.add_argument('--max_eval_rows',type=int,help='Smoke test only; all reports are marked subset')
    return parser
