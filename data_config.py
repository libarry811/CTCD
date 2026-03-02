
class DataConfig:
    data_name = ""
    root_dir = ""
    label_transform = "norm"

    def get_data_config(self, data_name):
        self.data_name = data_name
        if data_name == 'LEVIR':
            self.root_dir = 'D:/DeepLearning/dataset/LEVIR/'
        elif data_name == 'CDD':
            self.root_dir = r"D:\DeepLearning\dataset\CDD\Real\subset"
        elif data_name == 'DSIFN':
            self.root_dir = 'D:/DeepLearning/dataset/DSIFN'
        elif data_name == 'DSIFN512':
            self.root_dir = 'D:/Python/Change Detection/DSIFN512/'
        elif data_name == 'WHUCD':
            self.root_dir = 'D:/DeepLearning/dataset/WHUCD/'

        elif data_name == 'quick_start':
            self.root_dir = './samples/'
        else:
            raise TypeError('%s has not defined' % data_name)
        return self


if __name__ == '__main__':
    data = DataConfig().get_data_config(data_name='LEVIR')
    print(data.data_name)
    print(data.root_dir)
    print(data.label_transform)

