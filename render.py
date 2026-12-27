import sys

from painters.registry import select_gpu

if __name__ == "__main__":
    select_gpu(sys.argv[1:])
    from painters.render import main
    main()
