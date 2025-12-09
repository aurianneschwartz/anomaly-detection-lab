import os

def create_subfile_from_top_lines(input_path, output_path, num_lines):
    """
    This function takes as input an input path, an output path, and a number of lines.
    It extracts the first lines from the input file and writes them to the output file.
    """
    if num_lines <= 0:
        print("ERROR: num_lines must be strictly positive.")
        return

    if not os.path.exists(input_path):
        print(f"ERROR: Source file '{input_path}' not found.")
        return

    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    try:
        with open(input_path, 'r', encoding='utf-8', errors='ignore') as f_in, \
             open(output_path, 'w', encoding='utf-8') as f_out:

            count = 0

            for i, line in enumerate(f_in):
                if i >= num_lines:
                    break
                f_out.write(line)
                count += 1

        print(f"{count} lines have been written to '{output_path}'")

    except Exception as e:
        print(f"An unexpected error has occurred: {e}")


if __name__ == "__main__":

    create_subfile_from_top_lines(
        input_path='data/HDFS_v1/HDFS.log',
        output_path='data/HDFS_v1/HDFS_2M.log',
        num_lines=2000000
    )
