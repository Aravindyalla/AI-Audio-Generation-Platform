import os

def remove_suffix():
    for root, dirs, files in os.walk('.', topdown=False):
        for name in files:
            if ' (1)' in name:
                os.rename(os.path.join(root, name), os.path.join(root, name.replace(' (1)', '')))
        for name in dirs:
            if ' (1)' in name:
                os.rename(os.path.join(root, name), os.path.join(root, name.replace(' (1)', '')))

if __name__ == '__main__':
    remove_suffix()
