from multiprocessing import Pool, current_process, cpu_count

import time

work = (["A", 5], ["B", 2], ["C", 1], ["D", 3])


def work_log(work_data):
    print(" Process %s waiting %s seconds %s" %
          (work_data[0], work_data[1], current_process().name))
    time.sleep(int(work_data[1]))
    print(" Process %s Finished." % work_data[0])


def pool_handler():
    p = Pool(cpu_count())
    p.map(work_log, work)


if __name__ == '__main__':
    pool_handler()
