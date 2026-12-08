#!/usr/bin/env python3

# https://pypi.org/project/pyflowmeter/
# code copied from the above website

from pyflowmeter.sniffer import create_sniffer

def gen_sample_flows():
    sample_pcap = input("Path to sample pcap: ")
    sample_flow = input("Path to output file: ")
    sniffer = create_sniffer(
                input_file=sample_pcap,
                to_csv=True,
                output_file=sample_flow
            )

    sniffer.start()
    try:
        sniffer.join()
    except KeyboardInterrupt:
        print('Stopping the sniffer')
        sniffer.stop()
    finally:
        sniffer.join()

if __name__ == "__main__":
    gen_sample_flows()